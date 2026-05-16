import numpy as np
from models.vertex_mock import TextEmbeddingModel, GenerativeModel
from vectorstore.faiss_store import FAISSStore
from ingestion.metadata_extractor import MetadataExtractor
from ingestion.chunker import SemanticChunker
from retrieval.query_processor import QueryExpander, MultiQueryDecomposer
from retrieval.hybrid_search import ReciprocalRankFusion, MaximalMarginalRelevance, ContextWindowAssembler, ConfidenceScorer, HallucinationPreventer

def test_embedding_generation():
    model = TextEmbeddingModel()
    texts = ['Kubernetes pods restarting.', 'Database connection pool.']
    embeddings = model.get_embeddings(texts)
    assert len(embeddings) == 2
    assert len(embeddings[0]) == 384

def test_embeddings_are_normalised():
    model = TextEmbeddingModel()
    embeddings = model.get_embeddings(['test sentence'])
    norm = np.linalg.norm(embeddings[0])
    assert abs(norm - 1.0) < 0.01, f'Expected unit vector, got norm={norm}'

def test_vector_insertion():
    store = FAISSStore(embedding_dim=384)
    embeddings = [[0.1] * 384, [0.2] * 384]
    metadata = [{'id': 'doc1'}, {'id': 'doc2'}]
    store.add_embeddings(embeddings, metadata)
    assert store.index.ntotal == 2
    assert len(store.metadata) == 2

def test_cosine_retrieval_accuracy():
    model = TextEmbeddingModel()
    texts = ['Kubernetes pods are crashing due to memory limits', 'Database connection pool is exhausted', 'Redis cache eviction during traffic surge']
    embeddings = model.get_embeddings(texts)
    metadata = [{'id': 'k8s_doc', 'source': 'k8s.txt', 'category': 'incidents'}, {'id': 'db_doc', 'source': 'db.txt', 'category': 'incidents'}, {'id': 'redis_doc', 'source': 'redis.txt', 'category': 'incidents'}]
    store = FAISSStore(embedding_dim=384)
    store.add_embeddings(embeddings, metadata)
    query_emb = model.get_embeddings(['pod crash OOMKilled'])[0]
    results = store.search(query_emb, k=1)
    assert len(results) == 1
    assert results[0]['id'] == 'k8s_doc'

def test_metadata_filtered_search():
    store = FAISSStore(embedding_dim=3)
    embeddings = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    metadata = [{'id': 'a', 'category': 'incidents'}, {'id': 'b', 'category': 'deployment_guides'}, {'id': 'c', 'category': 'incidents'}]
    store.add_embeddings(embeddings, metadata)
    results = store.search([1, 0, 0], k=3, category_filter='incidents')
    assert all((r['category'] == 'incidents' for r in results))

def test_metadata_severity_extraction():
    extractor = MetadataExtractor()
    text = 'Pods entered CrashLoopBackOff state causing a production outage'
    meta = extractor.extract(text, 'incidents')
    assert meta['severity'] == 'critical'

def test_metadata_service_extraction():
    extractor = MetadataExtractor()
    text = 'The payment-service experienced high latency'
    meta = extractor.extract(text)
    assert 'payment-service' in meta['services']

def test_metadata_technology_extraction():
    extractor = MetadataExtractor()
    text = 'Redis cache eviction caused high latency on PostgreSQL read replicas'
    meta = extractor.extract(text)
    assert 'cache' in meta['technologies']
    assert 'database' in meta['technologies']

def test_metadata_error_code_extraction():
    extractor = MetadataExtractor()
    text = 'API returned HTTP 504 gateway timeout error'
    meta = extractor.extract(text)
    assert 'HTTP 504' in meta['error_codes']

def test_semantic_chunker_sentence_boundaries():
    chunker = SemanticChunker(max_chunk_sentences=2, overlap_sentences=1)
    docs = [{'source': 'test.txt', 'category': 'incidents', 'content': 'First sentence. Second sentence. Third sentence.'}]
    chunks = chunker.chunk_documents(docs)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk['content'].endswith('.')

def test_chunker_parent_linking():
    chunker = SemanticChunker(max_chunk_sentences=2, overlap_sentences=0)
    docs = [{'source': 'test.txt', 'category': 'incidents', 'content': 'First. Second. Third. Fourth.'}]
    chunks = chunker.chunk_documents(docs)
    assert all((c['parent_doc_id'] == 'test.txt' for c in chunks))

def test_chunker_neighbor_references():
    chunker = SemanticChunker(max_chunk_sentences=2, overlap_sentences=0)
    docs = [{'source': 'test.txt', 'category': 'incidents', 'content': 'A. B. C. D. E. F.'}]
    chunks = chunker.chunk_documents(docs)
    assert chunks[0]['prev_chunk_id'] is None
    assert chunks[0]['next_chunk_id'] == chunks[1]['id']
    assert chunks[-1]['next_chunk_id'] is None

def test_query_expansion():
    model = GenerativeModel()
    expander = QueryExpander(model)
    expanded = expander.expand_query('pods restarting')
    assert 'pods restarting' in expanded
    assert 'CrashLoopBackOff' in expanded

def test_multi_query_decomposition():
    model = GenerativeModel()
    decomposer = MultiQueryDecomposer(model)
    sub_queries = decomposer.decompose('pods crashing in production')
    assert len(sub_queries) == 3
    assert sub_queries[0] == 'pods crashing in production'
    assert 'root cause' in sub_queries[1].lower()

def test_intent_classification():
    model = GenerativeModel()
    result = model.classify_intent('deployment pipeline failing after merge')
    assert result['intent'] == 'deployment'
    assert result['confidence'] > 0

def test_rrf_fusion():
    rrf = ReciprocalRankFusion(k=60)
    list_a = [{'id': 'doc1'}, {'id': 'doc2'}, {'id': 'doc3'}]
    list_b = [{'id': 'doc2'}, {'id': 'doc1'}, {'id': 'doc4'}]
    fused = rrf.fuse([list_a, list_b])
    ids = [d['id'] for d in fused]
    assert ids[0] in ('doc1', 'doc2')
    assert ids[1] in ('doc1', 'doc2')
    assert fused[0]['rrf_score'] > fused[2]['rrf_score']

def test_mmr_diversification():
    mmr = MaximalMarginalRelevance(lambda_param=0.3)
    candidates = [{'id': 'a'}, {'id': 'b'}, {'id': 'c'}]
    embeddings = {'a': [1.0, 0.0, 0.0], 'b': [1.0, 0.0, 0.0], 'c': [0.0, 1.0, 0.0]}

    def lookup(doc_id):
        return embeddings.get(doc_id)
    query_emb = [1.0, 0.0, 0.0]
    results = mmr.rerank(candidates, query_emb, lookup, top_k=2)
    result_ids = [r['id'] for r in results]
    assert result_ids[0] == 'a'
    assert result_ids[1] == 'c'

def test_context_window_assembly():
    chunks = [{'id': 'd_0', 'content': 'Part one.', 'prev_chunk_id': None, 'next_chunk_id': 'd_1'}, {'id': 'd_1', 'content': 'Part two.', 'prev_chunk_id': 'd_0', 'next_chunk_id': 'd_2'}, {'id': 'd_2', 'content': 'Part three.', 'prev_chunk_id': 'd_1', 'next_chunk_id': None}]
    assembler = ContextWindowAssembler(chunks)
    enriched = assembler.assemble([chunks[1]], window_size=1)
    assert len(enriched) == 1
    ctx = enriched[0]['context_window']
    assert 'Part one.' in ctx
    assert 'Part two.' in ctx
    assert 'Part three.' in ctx
    assert len(enriched[0]['window_chunk_ids']) == 3

def test_confidence_scoring_composite():
    scorer = ConfidenceScorer()
    result = {'cosine_score': 0.85, 'rrf_score': 0.04, 'bm25_score': 5.0}
    score = scorer.score(result)
    assert 0.0 <= score <= 1.0
    assert score > 0.5

def test_hallucination_prevention():
    preventer = HallucinationPreventer(confidence_threshold=0.3)
    results = [{'confidence_score': 0.8, 'source': 'good.txt'}, {'confidence_score': 0.1, 'source': 'bad.txt'}, {'confidence_score': 0.5, 'source': 'ok.txt'}]
    filtered = preventer.filter_results(results)
    assert len(filtered) == 2
    sources = [r['source'] for r in filtered]
    assert 'bad.txt' not in sources
