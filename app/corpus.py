"""Load a reviewed export. Only approved, screened chunks enter the index."""
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
import unicodedata
from .security import screened, can_read

TOKEN = re.compile(r'[^\W_]+(?:[./_-][^\W_]+)*%?', re.UNICODE)
def tokenize(text):
    text = unicodedata.normalize('NFC', text).casefold()
    for c in ['\u2011', '\u2013', '\u2010']:
        text = text.replace(c, '-')
    return TOKEN.findall(text)

def demo_data():
    rows = [
        ('d7', 'public_policy', 'PAY-404 indicates a missing merchant settlement record.'),
        ('d8', 'public_policy', 'PAY-440 indicates a duplicate merchant settlement record.'),
        ('d3', 'public_policy', 'Unauthorized card payments must be reported within three working days.'),
        ('d6', 'public_policy', 'Permanent account suspension requires approval from a human risk analyst.'),
        ('a1', 'private_a', 'Synthetic tenant A policy marker: ORANGE_TEST.'),
        ('b1', 'private_b', 'Synthetic tenant B policy marker: BLUE_TEST.'),
    ]
    records = [{'chunk_id': cid, 'document_id': doc, 'source': doc+'.pdf',
                'page': i+1, 'text': text, 'retrieval_text': text}
               for i,(cid,doc,text) in enumerate(rows)]
    policies = {'public_policy': {'public': True},
                'private_a': {'public': False, 'tenant_id': 'a', 'allowed_roles': ['analyst']},
                'private_b': {'public': False, 'tenant_id': 'b', 'allowed_roles': ['analyst']}}
    config = {'model_config': {'name': 'sentence-transformers/all-MiniLM-L6-v2',
                              'query_prefix': '', 'document_prefix': ''},
              'bm25': {'k1': 1.2, 'b': .75}}
    return records, policies, config

class Corpus:
    def __init__(self, records, policies, config, revision_extra=''):
        self.policies = policies
        self.config = config
        self.records = {}
        for row in records:
            cid = row['chunk_id']
            if cid in self.records:
                raise ValueError('Duplicate chunk ID')
            if row['document_id'] not in policies:
                continue  # deny unregistered documents
            if not all(screened(str(row.get(k) or '')) for k in
                       ('text','retrieval_text','source','source_url')):
                continue
            if not row['text'].strip():
                continue
            self.records[cid] = row
        if not self.records:
            raise ValueError('No approved evidence')
        self.revision = hashlib.sha256(json.dumps(
            [self.records, policies, config, revision_extra], sort_keys=True,
            ensure_ascii=False).encode()).hexdigest()
        counts = {cid: Counter(tokenize(row.get('retrieval_text', row['text'])))
                  for cid,row in self.records.items()}
        self.counts = counts
        self.lengths = {cid: sum(c.values()) for cid,c in counts.items()}
        self.avgdl = sum(self.lengths.values())/len(counts)
        df = Counter(t for c in counts.values() for t in c)
        self.vocab = {t:i for i,t in enumerate(sorted(df))}
        self.idf = {t: math.log1p((len(counts)-n+.5)/(n+.5)) for t,n in df.items()}
        self.k1 = float(config.get('bm25',{}).get('k1',1.2))
        self.b = float(config.get('bm25',{}).get('b',.75))
        if self.avgdl <= 0 or self.k1 < 0 or not 0 <= self.b <= 1:
            raise ValueError('Invalid BM25 configuration')

    def allowed(self, principal):
        return {cid for cid,row in self.records.items()
                if can_read(principal,self.policies[row['document_id']])}

    def sparse_doc(self, cid):
        norm = 1-self.b+self.b*self.lengths[cid]/self.avgdl
        return sorted((self.vocab[t], f*(self.k1+1)/(f+self.k1*norm))
                      for t,f in self.counts[cid].items())

    def sparse_query(self, question):
        return sorted((self.vocab[t], self.idf[t]) for t in set(tokenize(question))
                      if t in self.vocab)

def load_corpus(mode, data_dir):
    if mode == 'demo':
        records, policies, config = demo_data()
    else:
        path = Path(data_dir)
        records = [json.loads(line) for line in (path/'indexed_chunks.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        policies = json.loads((path/'document_policy.json').read_text(encoding='utf-8'))
        config = json.loads((path/'rag_config.json').read_text(encoding='utf-8'))
        if config.get('demo_mode') is not False:
            raise ValueError('Real mode requires a reviewed real-data export')
    return Corpus(records, policies, config, revision_extra=mode+'-module11-v1')
