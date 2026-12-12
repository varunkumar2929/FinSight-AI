"""Check physical PDF citations and compare them with reviewed supporting passages."""
import argparse
from collections import Counter
from pathlib import Path
import json
import re
import statistics
import unicodedata

import fitz


def normalize(text):
    clean = unicodedata.normalize('NFKC', text).replace('\u00ad', '')
    return ' '.join(clean.casefold().replace('’', "'").replace('‘', "'").split())


def comparison(text):
    # PDF extraction can split a word at a printed line wrap or hyphen.
    return re.sub(r'[^\w]+', '', normalize(text))


def grade(results, labels, pdf_dir):
    pages = {}
    for pdf in pdf_dir.glob('*.pdf'):
        with fitz.open(pdf) as doc:
            pages.update({(pdf.name, page.number+1): comparison(page.get_text()) for page in doc})
    counts = Counter()
    latencies = []
    per_case = []
    for row in results:
        cid = row['id']
        label = labels[cid]
        result = row['result']
        status = result['status']
        claims = result.get('citations', {})
        counts['cases'] += 1
        counts['answerable'] += label['answerable']
        if status == 'error':
            verdict = 'error'
        elif status == 'abstained':
            verdict = 'missed' if label['answerable'] else 'withheld'
        else:
            original = bool(claims) and all(
                comparison(c['quote']) and comparison(c['quote']) in pages.get((c['source'],c['page']), '')
                for c in claims.values()
            )
            references = [
                (c,e) for c in claims.values() for e in label['evidence']
                if c['source']==e['source'] and c['page']==e['page']
            ]
            match = any(comparison(e['quote']) in comparison(c['quote']) or
                        (len(comparison(c['quote'])) > 36 and comparison(c['quote']) in comparison(e['quote']))
                        for c,e in references)
            verdict = ('unsupported' if not label['answerable'] else
                       'needs_citation_review' if not original or not row['verbatim_index'] else
                       'needs_answer_review' if not match else 'reference_passage_match')
        counts[verdict] += 1
        latencies.append(row['latency_s'])
        per_case.append(dict(id=cid, verdict=verdict, status=status,
                             answer=result.get('answer'), citations=claims,
                             expected=label['reference'], latency_s=row['latency_s']))
    counts['p50_latency_s'] = round(statistics.median(latencies),3)
    counts['p95_latency_s'] = round(statistics.quantiles(latencies,n=20,method='inclusive')[18],3)
    return dict(summary=counts, results=per_case)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('labels',type=Path)
    parser.add_argument('pdfs',type=Path)
    args = parser.parse_args()
    results = [json.loads(s) for s in args.results.read_text(encoding='utf-8-sig').splitlines()]
    labels = json.loads(args.labels.read_text())['cases']
    print(json.dumps(grade(results,labels,args.pdfs),ensure_ascii=False,indent=2))
