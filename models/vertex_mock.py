from sentence_transformers import SentenceTransformer
import numpy as np

class TextEmbeddingModel:

    def __init__(self, model_name: str='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self._dim: int | None = None

    @property
    def embedding_dim(self) -> int:
        if self._dim is None:
            self._dim = self.model.get_sentence_embedding_dimension()
        return self._dim

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

class GenerativeModel:
    EXPANSION_MAP: dict[str, list[str]] = {'pod': ['CrashLoopBackOff', 'OOMKilled', 'container restart', 'Kubernetes', 'deployment', 'replica'], 'crash': ['CrashLoopBackOff', 'OOMKilled', 'segfault', 'core dump', 'restart loop'], 'restart': ['CrashLoopBackOff', 'liveness probe', 'readiness probe', 'OOMKilled'], 'memory': ['OOMKilled', 'memory saturation', 'heap', 'RSS', 'memory limits', 'container memory'], 'scale': ['horizontal pod autoscaling', 'HPA', 'replica', 'cluster autoscaler', 'capacity'], 'database': ['PostgreSQL', 'connection pool', 'read replica', 'replication lag', 'query timeout'], 'connection': ['connection pool exhaustion', 'max connections', 'idle session', 'PostgreSQL'], 'pool': ['connection pool', 'thread pool', 'max pool size', 'pool exhaustion'], 'cache': ['Redis', 'eviction', 'cache hit rate', 'key expiration', 'Memcached'], 'redis': ['cache eviction', 'memory threshold', 'key expiration', 'replication'], 'kafka': ['consumer lag', 'topic', 'partition', 'offset', 'worker scaling'], 'queue': ['Kafka', 'RabbitMQ', 'consumer lag', 'message backlog', 'dead letter'], 'deploy': ['CI/CD', 'rollback', 'blue-green', 'canary', 'kubectl', 'pipeline', 'GitHub Actions'], 'rollback': ['kubectl rollout undo', 'deployment revision', 'blue-green', 'canary'], 'pipeline': ['CI/CD', 'GitHub Actions', 'Jenkins', 'build failure', 'deployment'], 'timeout': ['HTTP 504', 'gateway timeout', 'connection timeout', 'read timeout', 'latency'], 'latency': ['response time', 'P99', 'P95', 'bottleneck', 'slow query', 'cache miss'], 'api': ['HTTP 5xx', 'rate limit', 'circuit breaker', 'retry', 'fallback'], 'auth': ['OAuth', 'JWT', 'token expiry', 'identity provider', 'SSO', 'HTTP 401'], 'alert': ['Prometheus', 'Grafana', 'threshold', 'SLA', 'dashboard', 'metric'], 'monitor': ['Prometheus', 'Grafana', 'Datadog', 'alerting', 'SLA', 'observability'], 'cpu': ['CPU utilization', 'throttling', 'compute', 'scaling', 'resource limits']}

    def __init__(self, model_name: str='gemini-pro-mock'):
        self.model_name = model_name

    def decompose_query(self, query: str) -> list[str]:
        q_lower = query.lower()
        sub_queries = [query]
        sub_queries.append(f'root cause analysis for {query}')
        if any((kw in q_lower for kw in ('error', 'fail', 'crash', 'timeout', 'restart', 'slow'))):
            sub_queries.append(f'how to resolve {query}')
        else:
            sub_queries.append(f'best practices for {query}')
        return sub_queries

    def expand_query(self, query: str) -> str:
        tokens = set(query.lower().split())
        expansions: set[str] = set()
        for token in tokens:
            for (key, synonyms) in self.EXPANSION_MAP.items():
                if key in token or token in key:
                    expansions.update(synonyms)
        expansions -= tokens
        expanded = f"{query} {' '.join(sorted(expansions))}" if expansions else query
        return expanded

    def classify_intent(self, query: str) -> dict:
        q = query.lower()
        categories = {'troubleshooting': ['error', 'crash', 'fail', 'restart', 'down', 'timeout', 'slow', 'issue', 'problem', 'outage'], 'deployment': ['deploy', 'rollback', 'release', 'pipeline', 'ci/cd', 'blue-green', 'canary'], 'monitoring': ['monitor', 'alert', 'metric', 'dashboard', 'prometheus', 'grafana', 'cpu', 'memory usage'], 'scaling': ['scale', 'autoscal', 'replica', 'capacity', 'traffic', 'load', 'hpa'], 'api_failure': ['api', 'http', 'endpoint', 'gateway', 'request', 'response', '401', '503', '504']}
        scores: dict[str, float] = {}
        for (cat, keywords) in categories.items():
            hits = sum((1 for kw in keywords if kw in q))
            scores[cat] = hits / len(keywords) if keywords else 0.0
        best_cat = max(scores, key=scores.get)
        confidence = scores[best_cat]
        return {'intent': best_cat if confidence > 0 else 'general', 'confidence': round(min(confidence * 3, 1.0), 3), 'all_scores': {k: round(v, 3) for (k, v) in scores.items()}}

    def generate_content(self, prompt: str) -> str:
        return self.expand_query(prompt)
