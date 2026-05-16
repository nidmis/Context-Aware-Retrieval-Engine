import faiss
import numpy as np

class FAISSStore:

    def __init__(self, embedding_dim: int=384):
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.metadata: list[dict] = []

    def add_embeddings(self, embeddings: list[list[float]], metadata: list[dict]):
        if not embeddings:
            return
        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        self.metadata.extend(metadata)

    def search(self, query_embedding: list[float], k: int=5, category_filter: str | None=None, severity_filter: str | None=None) -> list[dict]:
        if self.index.ntotal == 0:
            return []
        fetch_k = k * 4 if category_filter or severity_filter else k
        vector = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(vector)
        (scores, indices) = self.index.search(vector, min(fetch_k, self.index.ntotal))
        results: list[dict] = []
        for (i, idx) in enumerate(indices[0]):
            if idx == -1 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            if category_filter and meta.get('category', '') != category_filter:
                continue
            if severity_filter and meta.get('severity', '') != severity_filter:
                continue
            result = meta.copy()
            result['cosine_score'] = float(scores[0][i])
            results.append(result)
            if len(results) >= k:
                break
        return results

    def get_embedding_by_id(self, doc_id: str) -> list[float] | None:
        for (i, meta) in enumerate(self.metadata):
            if meta.get('id') == doc_id:
                return self.index.reconstruct(i).tolist()
        return None
