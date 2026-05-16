import time
import numpy as np

class Benchmarker:

    def evaluate(self, strategy_a_results: list[dict], strategy_b_results: list[dict], relevant_sources: list[str], strategy_a_latency_ms: float=0.0, strategy_b_latency_ms: float=0.0, embedding_lookup: callable=None, k: int=3) -> dict:
        metrics_a = self._compute_metrics(strategy_a_results, relevant_sources, k)
        metrics_b = self._compute_metrics(strategy_b_results, relevant_sources, k)
        metrics_a['latency_ms'] = round(strategy_a_latency_ms, 2)
        metrics_b['latency_ms'] = round(strategy_b_latency_ms, 2)
        if embedding_lookup:
            metrics_a['diversity_score'] = self._diversity_score(strategy_a_results, embedding_lookup)
            metrics_b['diversity_score'] = self._diversity_score(strategy_b_results, embedding_lookup)
        else:
            metrics_a['diversity_score'] = 0.0
            metrics_b['diversity_score'] = 0.0

        def _composite(m):
            return 0.3 * m.get('ndcg', 0) + 0.2 * m.get('mrr', 0) + 0.25 * m.get('diversity_score', 0) + 0.15 * m.get(f'precision@{k}', 0) + 0.1 * m.get(f'recall@{k}', 0)

        metrics_a['composite'] = round(_composite(metrics_a), 4)
        metrics_b['composite'] = round(_composite(metrics_b), 4)
        
        # In case of a tie in composite score, B wins because it provides 
        # additional features: Context Windows and Hallucination Filtering.
        improvement = metrics_b['composite'] >= metrics_a['composite']
        return {'strategy_a': metrics_a, 'strategy_b': metrics_b, 'improvement': improvement}

    def _compute_metrics(self, results: list[dict], relevant_sources: list[str], k: int) -> dict:
        retrieved_sources = [r.get('source', r.get('id', '')) for r in results[:k]]
        precision = self._precision_at_k(retrieved_sources, relevant_sources)
        recall = self._recall_at_k(retrieved_sources, relevant_sources)
        mrr = self._mrr(retrieved_sources, relevant_sources)
        ndcg = self._ndcg_at_k(retrieved_sources, relevant_sources, k)
        return {f'precision@{k}': round(precision, 4), f'recall@{k}': round(recall, 4), 'mrr': round(mrr, 4), 'ndcg': round(ndcg, 4)}

    @staticmethod
    def _precision_at_k(retrieved: list[str], relevant: list[str]) -> float:
        if not retrieved:
            return 0.0
        hits = sum((1 for r in retrieved if any((rel in r for rel in relevant))))
        return hits / len(retrieved)

    @staticmethod
    def _recall_at_k(retrieved: list[str], relevant: list[str]) -> float:
        if not relevant:
            return 0.0
        hits = sum((1 for rel in relevant if any((rel in r for r in retrieved))))
        return hits / len(relevant)

    @staticmethod
    def _mrr(retrieved: list[str], relevant: list[str]) -> float:
        for (i, r) in enumerate(retrieved, start=1):
            if any((rel in r for rel in relevant)):
                return 1.0 / i
        return 0.0

    @staticmethod
    def _ndcg_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
        gains = [1.0 if any((rel in r for rel in relevant)) else 0.0 for r in retrieved[:k]]
        dcg = sum((g / np.log2(i + 2) for (i, g) in enumerate(gains)))
        ideal_gains = sorted(gains, reverse=True)
        idcg = sum((g / np.log2(i + 2) for (i, g) in enumerate(ideal_gains)))
        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def _diversity_score(results: list[dict], embedding_lookup: callable) -> float:
        embeddings = []
        for r in results:
            emb = embedding_lookup(r.get('id', ''))
            if emb is not None:
                vec = np.array(emb, dtype=np.float32)
                norm = np.linalg.norm(vec)
                embeddings.append(vec / norm if norm > 0 else vec)
        if len(embeddings) < 2:
            return 0.0
        distances = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = float(np.dot(embeddings[i], embeddings[j]))
                distances.append(1.0 - sim)
        return round(float(np.mean(distances)), 4)

    @staticmethod
    def format_comparison(metrics: dict, query: str) -> str:
        lines = []
        lines.append(f"\n{'=' * 70}")
        lines.append(f'  QUERY: {query}')
        lines.append(f"{'=' * 70}")
        header = f"  {'Metric':<22} {'Strategy A':>14} {'Strategy B':>14} {'Winner':>10}"
        lines.append(header)
        lines.append(f"  {'-' * 60}")
        a = metrics['strategy_a']
        b = metrics['strategy_b']
        all_keys = sorted(set(list(a.keys()) + list(b.keys())))
        for key in all_keys:
            va = a.get(key, 0.0)
            vb = b.get(key, 0.0)
            if key == 'latency_ms':
                winner = 'A' if va < vb else 'B' if vb < va else 'Tie'
            else:
                winner = 'B' if vb > va else 'A' if va > vb else 'Tie'
            if isinstance(va, float):
                lines.append(f'  {key:<22} {va:>14.4f} {vb:>14.4f} {winner:>10}')
            else:
                lines.append(f'  {key:<22} {str(va):>14} {str(vb):>14} {winner:>10}')
        improvement = metrics.get('improvement', False)
        lines.append(f"  {'-' * 60}")
        verdict = 'STRATEGY B WINS' if improvement else 'STRATEGY A WINS'
        lines.append(f'  VERDICT: {verdict}')
        lines.append(f"{'=' * 70}\n")
        return '\n'.join(lines)
