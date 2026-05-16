# Adaptive Incident Resolution RAG Engine - Technical Documentation

This document provides a comprehensive overview of the **Advanced Context-Aware RAG Engine**, explaining the architecture, advanced retrieval logic, and instructions for execution and testing.

---

## 1. Project Overview
The **Adaptive Incident Resolution RAG Engine** is a production-grade system designed to retrieve operational knowledge (incident reports, deployment guides, etc.) with high precision. It replaces "naive" retrieval with a multi-stage pipeline using 8 advanced RAG techniques to ensure context-awareness and hallucination prevention.

---

## 2. System Architecture & Process

The system is organized into four distinct layers:

### A. Data Ingestion Layer
1.  **Document Loading**: Recursively scans the `data/` directory for incident and guide files.
2.  **Semantic Chunking**: Instead of character-based splitting, it uses NLP sentence boundaries to ensure chunks are semantically complete.
3.  **Parent-Document Linking**: Every chunk maintains `prev_chunk_id` and `next_chunk_id` pointers to its original neighbors for later context reconstruction.
4.  **Metadata Extraction**: Automatically extracts attributes like **Severity, Affected Services, Technologies**, and **Error Codes** from raw text.
5.  **Vectorization**: Normalizes embeddings and stores them in a FAISS `IndexFlatIP` for true Cosine Similarity search.

### B. Query Processing Layer
1.  **Intent Classification**: Identifies the query's domain (e.g., "deployment" vs "monitoring") to apply dynamic filters.
2.  **Multi-Query Decomposition**: Expands a single user query into three distinct sub-queries (Original, Root Cause, Resolution) to increase retrieval recall.

### C. Advanced Retrieval Layer
1.  **Hybrid Search**: Merges dense vector results (FAISS) with sparse keyword results (BM25).
2.  **Reciprocal Rank Fusion (RRF)**: Merges multiple ranked lists into one using a rank-based formula (k=60), ensuring consistency across different search methodologies.
3.  **Maximal Marginal Relevance (MMR)**: Re-ranks results to maximize diversity, preventing the top-K from being filled with redundant, near-identical chunks.
4.  **Context Window Assembly**: Once a chunk is retrieved, the engine "stitches" its neighbors back together to provide a broader context window for the generative response.

### D. Evaluation Layer
1.  **Confidence Scoring**: Computes a [0-1] confidence score based on Cosine similarity and RRF signals.
2.  **Benchmarking**: Compares "Strategy A" (Raw Vector Search) against "Strategy B" (Advanced AI Pipeline) using IR metrics like **NDCG, MRR, Precision, Recall**, and **Diversity Score**.

---

## 3. Advanced Features Explained

| Feature | Description |
| :--- | :--- |
| **Semantic RAG** | Uses sentence-aware splitting to avoid cutting off critical context mid-sentence. |
| **RRF Fusion** | The industry standard for merging Vector + Keyword search results without score scaling issues. |
| **MMR Diversification** | Penalizes semantic similarity between results to ensure the LLM gets a "wide" view of the problem. |
| **Parent-Link Context** | Solves the "lost in the middle" problem by retrieving surrounding paragraphs of a matched chunk. |

---

## 4. How to Run

### Prerequisites
Ensure you have the dependencies installed:
```powershell
pip install -r requirements.txt
```

### Execution
To run the full end-to-end benchmark (which ingests data and evaluates 6 complex queries):
```powershell
python main.py
```

---

## 5. How to Test

We use `pytest` to verify the mathematical and logical integrity of the engine.

### Run All Tests
```powershell
python -m pytest tests/test_rag.py -v
```

### What is tested?
- **Cosine Accuracy**: Verifies that normalized vectors yield correct similarity rankings.
- **MMR Logic**: Ensures the diversification algorithm actually prefers different chunks over duplicates.
- **RRF Math**: Validates the rank fusion formula correctly aggregates scores.
- **Metadata Extraction**: Confirms that Regex/Heuristic patterns correctly identify severity and error codes.
- **Context Assembly**: Verifies that neighbor-linking correctly reconstructs text windows.

---

## 6. Benchmark Report
The engine now generates a premium, visual **Benchmark Report** in HTML format (`benchmark_report.html`) after every execution.

### Key Visualizations:
- **Strategy Comparison**: Bar charts comparing Composite Scores for each query.
- **Metrics Profile**: A radar chart visualizing the balance between NDCG, MRR, Diversity, and Composite scores.
- **Detailed Audit**: A filterable table showing specific query results, winners, and sub-metrics.

To view the report, simply open `benchmark_report.html` in any modern browser after running `main.py`.

---

## 7. Strategy Comparison (A vs B)

| Feature | Strategy A (Baseline) | Strategy B (Advanced) |
| :--- | :--- | :--- |
| **Search Type** | Dense (Vector) only | Hybrid (Vector + Sparse) |
| **Query Logic** | Direct Embedding | Decomposition + Expansion |
| **Ranking** | Cosine Similarity | RRF (Reciprocal Rank Fusion) |
| **Diversity** | None (Top-K) | MMR (Maximal Marginal Relevance) |
| **Context** | Single Chunk | Sliding Context Window |

### Why Strategy B?
Strategy B handles **vocabulary mismatch** through expansion and **semantic redundancy** through MMR, resulting in a more robust "composite" performance even if raw latency is slightly higher.

---

## 8. Technical Design Decisions

### Similarity Metric: Cosine vs. Euclidean
We chose **Cosine Similarity** (implemented via normalized `IndexFlatIP` in FAISS). 
- **Cosine Similarity** measures the *angle* between vectors, making it invariant to document length (magnitude). In RAG, this is superior because a short relevant chunk should match a query as strongly as a long one.
- **Euclidean Distance (L2)** measures the *distance* between points. It is sensitive to magnitude, which can penalize longer documents even if they are semantically identical.

### Migration to Vertex AI Vector Search (Production)
To scale this to millions of documents:
1.  **Export Embeddings**: Save the current FAISS vectors and metadata to JSONL format in a GCS bucket.
2.  **Create Index**: Use `aiplatform.MatchingEngineIndex.create_tree_ah_index()` for Approximate Nearest Neighbor (ANN) search.
3.  **Deploy Endpoint**: Deploy the index to a `MatchingEngineIndexEndpoint` for low-latency, auto-scaling retrieval.
4.  **Update Retrieval**: Replace the `faiss_store.py` logic with the Vertex AI SDK `match` call.

---

## 9. Project Structure
