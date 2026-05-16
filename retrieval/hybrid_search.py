from rank_bm25 import BM25Okapi
import numpy as np

class ReciprocalRankFusion:

    def __init__(self, k: int=60):
        self.k = k

    def fuse(self, ranked_lists: list[list[dict]], id_key: str='id') -> list[dict]:
        scores: dict[str, float] = {}
        doc_map: dict[str, dict] = {}
        for ranked_list in ranked_lists:
            for (rank, doc) in enumerate(ranked_list, start=1):
                doc_id = doc[id_key]
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.k + rank)
                if doc_id not in doc_map:
                    doc_map[doc_id] = doc.copy()
        for (doc_id, score) in scores.items():
            doc_map[doc_id]['rrf_score'] = round(score, 6)
        fused = sorted(doc_map.values(), key=lambda x: x['rrf_score'], reverse=True)
        return fused

class MaximalMarginalRelevance:

    def __init__(self, lambda_param: float=0.7):
        self.lambda_param = lambda_param

    def rerank(self, candidates: list[dict], query_embedding: list[float], embedding_lookup: callable, top_k: int=3) -> list[dict]:
        if not candidates:
            return []
        q_vec = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm
        cand_vecs = []
        for c in candidates:
            emb = embedding_lookup(c['id'])
            if emb is not None:
                vec = np.array(emb, dtype=np.float32)
                norm = np.linalg.norm(vec)
                cand_vecs.append(vec / norm if norm > 0 else vec)
            else:
                cand_vecs.append(q_vec * 0)
        selected: list[int] = []
        selected_vecs: list[np.ndarray] = []
        remaining = set(range(len(candidates)))
        for _ in range(min(top_k, len(candidates))):
            best_idx = -1
            best_score = -float('inf')
            for idx in remaining:
                relevance = float(np.dot(q_vec, cand_vecs[idx]))
                if selected_vecs:
                    similarities = [float(np.dot(cand_vecs[idx], sv)) for sv in selected_vecs]
                    max_sim = max(similarities)
                else:
                    max_sim = 0.0
                mmr = self.lambda_param * relevance - (1 - self.lambda_param) * max_sim
                if mmr > best_score:
                    best_score = mmr
                    best_idx = idx
            if best_idx == -1:
                break
            selected.append(best_idx)
            selected_vecs.append(cand_vecs[best_idx])
            remaining.discard(best_idx)
        results = []
        for idx in selected:
            doc = candidates[idx].copy()
            doc['mmr_selected'] = True
            results.append(doc)
        return results

class ContextWindowAssembler:

    def __init__(self, all_chunks: list[dict]):
        self._chunk_map: dict[str, dict] = {c['id']: c for c in all_chunks}

    def assemble(self, selected_chunks: list[dict], window_size: int=1) -> list[dict]:
        enriched = []
        for chunk in selected_chunks:
            context_parts = []
            chunk_id = chunk['id']
            prev_ids = []
            current = chunk
            for _ in range(window_size):
                prev_id = current.get('prev_chunk_id')
                if prev_id and prev_id in self._chunk_map:
                    prev_ids.insert(0, prev_id)
                    current = self._chunk_map[prev_id]
                else:
                    break
            next_ids = []
            current = chunk
            for _ in range(window_size):
                next_id = current.get('next_chunk_id')
                if next_id and next_id in self._chunk_map:
                    next_ids.append(next_id)
                    current = self._chunk_map[next_id]
                else:
                    break
            for pid in prev_ids:
                context_parts.append(self._chunk_map[pid]['content'])
            context_parts.append(chunk['content'])
            for nid in next_ids:
                context_parts.append(self._chunk_map[nid]['content'])
            enriched_chunk = chunk.copy()
            enriched_chunk['context_window'] = ' '.join(context_parts)
            enriched_chunk['window_chunk_ids'] = prev_ids + [chunk_id] + next_ids
            enriched.append(enriched_chunk)
        return enriched

class HybridRetriever:

    def __init__(self, faiss_store, text_chunks: list[dict]):
        self.faiss_store = faiss_store
        self.documents = text_chunks
        self.rrf = ReciprocalRankFusion(k=60)
        self.mmr = MaximalMarginalRelevance(lambda_param=0.7)
        self.context_assembler = ContextWindowAssembler(text_chunks)
        tokenized_corpus = [doc['content'].lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def _bm25_search(self, query_text: str, top_k: int=10) -> list[dict]:
        if self.bm25 is None:
            return []
        tokenized_query = query_text.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in ranked_indices:
            if scores[idx] > 0:
                doc = self.documents[idx].copy()
                doc['bm25_score'] = float(scores[idx])
                results.append(doc)
        return results

    def retrieve(self, query_text: str, query_embedding: list[float], top_k: int=3, sub_query_embeddings: list[list[float]] | None=None, category_filter: str | None=None) -> list[dict]:
        ranked_lists: list[list[dict]] = []
        all_embeddings = [query_embedding]
        if sub_query_embeddings:
            all_embeddings.extend(sub_query_embeddings)
        for emb in all_embeddings:
            vec_results = self.faiss_store.search(emb, k=top_k * 3, category_filter=category_filter)
            if vec_results:
                ranked_lists.append(vec_results)
        bm25_results = self._bm25_search(query_text, top_k=top_k * 3)
        if bm25_results:
            ranked_lists.append(bm25_results)
        if not ranked_lists:
            return []
        fused = self.rrf.fuse(ranked_lists)
        mmr_results = self.mmr.rerank(fused, query_embedding, embedding_lookup=self.faiss_store.get_embedding_by_id, top_k=top_k)
        enriched = self.context_assembler.assemble(mmr_results, window_size=1)
        return enriched

class ConfidenceScorer:

    def score(self, result: dict) -> float:
        cosine = result.get('cosine_score', 0.0)
        rrf = result.get('rrf_score', 0.0)
        has_bm25 = 1.0 if result.get('bm25_score', 0) > 0 else 0.0
        rrf_normalised = min(rrf * 20, 1.0)
        composite = 0.5 * cosine + 0.3 * rrf_normalised + 0.2 * has_bm25
        return round(min(composite, 1.0), 4)

class HallucinationPreventer:

    def __init__(self, confidence_threshold: float=0.15):
        self.threshold = confidence_threshold

    def filter_results(self, results: list[dict]) -> list[dict]:
        filtered = []
        for res in results:
            score = res.get('confidence_score', 0.0)
            if score >= self.threshold:
                res['hallucination_risk'] = 'low' if score > 0.5 else 'medium'
                filtered.append(res)
        return filtered
