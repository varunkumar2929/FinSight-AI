"""Only the service layer may build model context and resolve citations."""
import json
import logging
import time
from .generation import messages
from .schemas import Answer, Citation, Generated
from .security import screened

log = logging.getLogger('uvicorn.error').getChild('finsight')

def abstain():
    return Answer(status='abstained',answer='Insufficient verified evidence in the available documents.')

class RAGService:
    def __init__(self,corpus,retriever,models):
        self.corpus,self.retriever,self.models=corpus,retriever,models
    def ask(self,question,principal):
        if not screened(question):
            return abstain()
        allowed=self.corpus.allowed(principal)
        if not allowed:
            return abstain()
        extractive=getattr(self.models,'extractive',False)
        depth = 6
        if extractive:
            from .answer_core import date_scope, is_polar, normalize_question
            allowed=date_scope(question,self.corpus.records,allowed)
            question = normalize_question(question)
            depth = 24 if is_polar(question) else 16
        if not allowed:
            return abstain()
        query = self.models.search_question(question) if extractive else question
        t=time.perf_counter()
        ids=self.retriever.search(query,allowed,depth=40 if extractive else 20)
        if any(cid not in allowed for cid in ids):
            raise PermissionError('Unauthorized candidate')
        records=[self.corpus.records[cid] for cid in dict.fromkeys(ids)]
        ranked=self.models.rank(query,records) if records else []
        log.info('retrieval_and_rerank_ms=%.1f candidates=%d',(time.perf_counter()-t)*1000,len(records))
        sources={}
        for row in ranked[:depth]:
            if row['chunk_id'] not in allowed:
                raise PermissionError('Unauthorized ranked result')
            row=self.corpus.records[row['chunk_id']]
            if not all(screened(str(row.get(k) or '')) for k in ('text','retrieval_text','source','source_url')):
                continue
            proposed={**sources,f'S{len(sources)+1}':row}
            if extractive or self.models.fits(messages(question,proposed)):
                sources=proposed
            if len(sources)>=(depth if extractive else 5):
                break
        if not sources:
            return abstain()
        t=time.perf_counter()
        if extractive:
            raw = self.models.generate(question, sources, search_question=query)
        else:
            raw = self.models.generate(question, sources)
        log.info('generation_ms=%.1f',(time.perf_counter()-t)*1000)
        try:
            generated=Generated.model_validate_json(raw)
        except ValueError:
            return abstain()
        if generated.status!='answered' or not generated.claims:
            return abstain()
        citations={}
        lines=[]
        t=time.perf_counter()
        for i,item in enumerate(generated.claims,1):
            row=sources.get(item.source_id)
            quote=' '.join(item.quote.split())
            claim=' '.join(item.claim.split())
            if not row or not quote or not claim or quote not in ' '.join(row['text'].split()):
                return abstain()
            if not self.models.verify(quote,claim):
                return abstain()
            # Unique output citation IDs preserve each claim's separate quote.
            cid=f'C{i}'
            citations[cid]=Citation(source=row['source'],page=row['page'],quote=quote,publication_date=row.get('publication_date'),document_status=row.get('document_status'),withdrawal_marker_seen=row.get('withdrawal_marker_seen'))
            if row.get('document_status') == 'historical_status_not_verified' or row.get('withdrawal_marker_seen'):
                publication = row.get('publication_date') or 'undated'
                status = 'marked withdrawn' if row.get('withdrawal_marker_seen') else 'current status unverified'
                lines.append(f"In the {publication} document ({status}): {claim} [{cid}]")
            else:
                lines.append(f'{claim} [{cid}]')
        answer=Answer(status='answered',answer='\n'.join(lines),citations=citations)
        log.info('verification_ms=%.1f claims=%d',(time.perf_counter()-t)*1000,len(lines))
        if not screened(answer.model_dump_json()):
            return abstain()
        return answer
