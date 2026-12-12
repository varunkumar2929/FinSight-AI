"""Qdrant stores named dense and sparse vectors; filters run before fusion."""
import hashlib
import math
import uuid
from .corpus import tokenize

def demo_embedding(text, dim=128):
    # Stable feature hashing, NOT a Transformer embedding.
    vector = [0.0]*dim
    for term in tokenize(text):
        i = int.from_bytes(hashlib.sha256(term.encode()).digest()[:4], 'big') % dim
        vector[i] += 1.0
    norm = math.sqrt(sum(v*v for v in vector)) or 1.0
    return [v/norm for v in vector]

class QdrantRetriever:
    def __init__(self, url, corpus, embed, dimension):
        from qdrant_client import QdrantClient, models
        self.m = models
        self.client = QdrantClient(url=url, timeout=20)
        self.corpus, self.embed = corpus, embed
        self.collection = 'finsight_'+corpus.revision[:24]
        self.point_ids = {cid: str(uuid.uuid5(uuid.NAMESPACE_URL, cid)) for cid in corpus.records}
        # Single writer at startup. Do not start several workers against a new revision.
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection,
                vectors_config={'dense': models.VectorParams(size=dimension, distance=models.Distance.COSINE)},
                sparse_vectors_config={'bm25': models.SparseVectorParams()})
        # Re-upsert on startup to recover interrupted indexing. Old revisions remain isolated.
        ids = list(corpus.records)
        for start in range(0,len(ids),64):
            points = []
            for cid in ids[start:start+64]:
                row = corpus.records[cid]
                vec = {'dense': embed(row.get('retrieval_text',row['text']), False)}
                sparse = corpus.sparse_doc(cid)
                if sparse:
                    vec['bm25'] = self._sparse(sparse)
                points.append(models.PointStruct(id=self.point_ids[cid],vector=vec,payload={'chunk_id':cid}))
            self.client.upsert(self.collection,points=points,wait=True)
        if self.client.count(self.collection,exact=True).count != len(ids):
            raise RuntimeError('Index count mismatch')
        self.client.create_payload_index(self.collection,field_name='chunk_id',field_schema=models.PayloadSchemaType.KEYWORD,wait=True)

    def _sparse(self, weights):
        return self.m.SparseVector(indices=[i for i,_ in weights],values=[v for _,v in weights])

    def search(self, question, allowed, depth=20):
        if not allowed:
            return []
        m = self.m
        f = m.Filter(must=[m.FieldCondition(key='chunk_id',match=m.MatchAny(any=sorted(allowed)))])
        dense = self.embed(question, True)
        sparse = self.corpus.sparse_query(question)
        if sparse:
            prefetch = [m.Prefetch(query=dense,using='dense',filter=f,limit=max(30,depth)),
                        m.Prefetch(query=self._sparse(sparse),using='bm25',filter=f,limit=max(30,depth))]
            response = self.client.query_points(self.collection,prefetch=prefetch,
                        query=m.FusionQuery(fusion=m.Fusion.RRF),query_filter=f,limit=depth,with_payload=True)
        else:
            response = self.client.query_points(self.collection,query=dense,using='dense',query_filter=f,limit=depth,with_payload=True)
        ids = [p.payload['chunk_id'] for p in response.points]
        if any(cid not in allowed for cid in ids):
            raise PermissionError('retriever violated filter')
        return ids

    def ready(self):
        return self.client.collection_exists(self.collection)
    def close(self):
        self.client.close()
