# Retrieval Benchmark: Strategy A vs Strategy B

This report provides evidence of retrieval performance across complex queries.

## Comparison Table

| Query | Strategy A (Baseline) | Strategy B (AI-Enhanced) | NDCG (B) | Composite (B) |
| :--- | :--- | :--- | :--- | :--- |
| How does the system handle peak load? | scaling_005.txt, scaling_003.txt, monitoring_001.txt | scaling_005.txt, monitoring_001.txt, scaling_003.txt | 0.0000 | 0.1459 |
| database connection pool exhaustion | incident_002.txt, noise_db_02.txt, noise_db_01.txt | incident_002.txt, scaling_002.txt, noise_db_02.txt | 1.0000 | 0.7993 |
| Kubernetes pods are restarting randomly during the sale | incident_001.txt, monitoring_002.txt, deployment_001.txt | incident_001.txt, deployment_001.txt, monitoring_002.txt | 1.0000 | 0.7512 |
| deployment pipeline failing after code merge | deployment_001.txt, deployment_003.txt, noise_distractor_01.txt | deployment_001.txt, deployment_002.txt, api_failure_005.txt | 1.0000 | 0.7962 |
| latency bottleneck in memory store | incident_003.txt, monitoring_003.txt, scaling_002.txt | incident_003.txt, monitoring_002.txt, deployment_004.txt | 1.0000 | 0.8280 |
| HTTP 504 gateway timeout on checkout endpoint | api_failure_001.txt, monitoring_005.txt, api_failure_004.txt | api_failure_001.txt, incident_002.txt, monitoring_005.txt | 1.0000 | 0.7974 |
| how to rollback a broken production release | deployment_001.txt, deployment_003.txt, deployment_004.txt | deployment_001.txt, incident_002.txt, incident_003.txt | 1.0000 | 0.8549 |
| CPU utilization alert threshold reached | monitoring_001.txt, monitoring_005.txt, monitoring_004.txt | monitoring_001.txt, monitoring_005.txt, scaling_001.txt | 1.0000 | 0.8219 |

## Strategy Definitions
- **Strategy A**: Raw Vector Search using direct sentence embeddings.
- **Strategy B**: AI-Enhanced pipeline including Multi-Query decomposition, expansion, and RRF fusion.