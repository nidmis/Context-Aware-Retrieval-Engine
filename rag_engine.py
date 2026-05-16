import time
from ingestion.document_loader import DocumentLoader
from ingestion.preprocessor import Preprocessor
from ingestion.chunker import SemanticChunker
from ingestion.metadata_extractor import MetadataExtractor
from models.vertex_mock import TextEmbeddingModel, GenerativeModel
from vectorstore.faiss_store import FAISSStore
from retrieval.query_processor import IntentClassifier, QueryExpander, MultiQueryDecomposer, QueryEntityExtractor
from retrieval.hybrid_search import HybridRetriever, ConfidenceScorer, HallucinationPreventer
from evaluation.benchmarker import Benchmarker

class RAGEngine:

    def __init__(self):
        self.loader = DocumentLoader()
        self.preprocessor = Preprocessor()
        self.chunker = SemanticChunker(max_chunk_sentences=8, overlap_sentences=2)
        self.metadata_extractor = MetadataExtractor()
        self.embedding_model = TextEmbeddingModel()
        self.generative_model = GenerativeModel()
        self.faiss_store = FAISSStore(embedding_dim=self.embedding_model.embedding_dim)
        self.intent_classifier = IntentClassifier(self.generative_model)
        self.query_expander = QueryExpander(self.generative_model)
        self.multi_query_decomposer = MultiQueryDecomposer(self.generative_model)
        self.entity_extractor = QueryEntityExtractor()
        self.hybrid_retriever = None
        self.confidence_scorer = ConfidenceScorer()
        self.hallucination_preventer = HallucinationPreventer(confidence_threshold=0.1)
        self.benchmarker = Benchmarker()
        self._chunks: list[dict] = []

    def ingest_data(self, data_path: str):
        print('  [1/5] Loading raw documents...')
        raw_documents = self.loader.load_documents(data_path)
        print(f'        -> Loaded {len(raw_documents)} documents')
        print('  [2/5] Preprocessing and cleaning...')
        for doc in raw_documents:
            doc['content'] = self.preprocessor.clean_text(doc['content'])
        print('  [3/5] Semantic chunking with sentence boundaries...')
        self._chunks = self.chunker.chunk_documents(raw_documents)
        print(f'        -> Created {len(self._chunks)} chunks')
        print('  [4/5] Extracting metadata (severity, services, technologies)...')
        for chunk in self._chunks:
            meta = self.metadata_extractor.extract(chunk['content'], chunk['category'])
            chunk.update(meta)
        print('  [5/5] Generating embeddings and indexing in FAISS...')
        texts = [chunk['content'] for chunk in self._chunks]
        embeddings = self.embedding_model.get_embeddings(texts)
        self.faiss_store.add_embeddings(embeddings, self._chunks)
        print(f'        -> Indexed {self.faiss_store.index.ntotal} vectors (dim={self.faiss_store.embedding_dim})')
        self.hybrid_retriever = HybridRetriever(self.faiss_store, self._chunks)

    def retrieve_strategy_a(self, query: str, top_k: int=3) -> list[dict]:
        query_embedding = self.embedding_model.get_embeddings([query])[0]
        results = self.faiss_store.search(query_embedding, k=top_k)
        return results

    def retrieve_strategy_b(self, query: str, top_k: int=3) -> list[dict]:
        intent = self.intent_classifier.classify(query)
        entities = self.entity_extractor.extract(query)
        sub_queries = self.multi_query_decomposer.decompose(query)
        expanded_queries = [self.query_expander.expand_query(sq) for sq in sub_queries]
        all_embeddings = self.embedding_model.get_embeddings(expanded_queries)
        primary_embedding = all_embeddings[0]
        sub_embeddings = all_embeddings[1:] if len(all_embeddings) > 1 else None
        category_filter = None
        if intent['confidence'] >= 0.5:
            cat_map = {'deployment': 'deployment_guides', 'monitoring': 'monitoring', 'scaling': 'scaling', 'api_failure': 'api_failures'}
            category_filter = cat_map.get(intent['intent'])
        expanded_text = ' '.join(expanded_queries)
        results = self.hybrid_retriever.retrieve(query_text=expanded_text, query_embedding=primary_embedding, top_k=top_k, sub_query_embeddings=sub_embeddings, category_filter=category_filter)
        for res in results:
            res['confidence_score'] = self.confidence_scorer.score(res)
            res['intent'] = intent
        filtered = self.hallucination_preventer.filter_results(results)
        return filtered

    def benchmark_query(self, query: str, relevant_sources: list[str], top_k: int=3) -> dict:
        t0 = time.perf_counter()
        results_a = self.retrieve_strategy_a(query, top_k=top_k)
        latency_a = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        results_b = self.retrieve_strategy_b(query, top_k=top_k)
        latency_b = (time.perf_counter() - t0) * 1000
        metrics = self.benchmarker.evaluate(strategy_a_results=results_a, strategy_b_results=results_b, relevant_sources=relevant_sources, strategy_a_latency_ms=latency_a, strategy_b_latency_ms=latency_b, embedding_lookup=self.faiss_store.get_embedding_by_id, k=top_k)
        return {'query': query, 'strategy_a_results': results_a, 'strategy_b_results': results_b, 'metrics': metrics}
