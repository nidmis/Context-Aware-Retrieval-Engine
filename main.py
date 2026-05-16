import json
from rag_engine import RAGEngine
from evaluation.benchmarker import Benchmarker
from evaluation.report_generator import ReportGenerator

def main():
    print('=' * 70)
    print('  ADAPTIVE INCIDENT RESOLUTION RAG ENGINE')
    print('  Context-Aware Retrieval with Semantic RAG and Vector Search')
    print('=' * 70)
    print('\n>> PHASE 1: DATA INGESTION PIPELINE')
    print('-' * 40)
    engine = RAGEngine()
    engine.ingest_data('data')
    print('[OK] Ingestion complete.\n')
    # Load test queries from external file
    with open('evaluation/test_queries.json', 'r') as f:
        test_queries = json.load(f)

    print('>> PHASE 2 and 3: QUERY PROCESSING + BENCHMARKING')
    print('-' * 40)
    all_metrics = []
    comparison_report = []

    for (i, tq) in enumerate(test_queries, 1):
        print(f"\n  Test {i}/{len(test_queries)}: {tq['description']}")
        report = engine.benchmark_query(tq['query'], tq['relevant'])
        all_metrics.append(report)
        
        # Build comparison data
        comp_entry = {
            "query": tq['query'],
            "strategy_a": [res['source'] for res in report['strategy_a_results'][:3]],
            "strategy_b": [res['source'] for res in report['strategy_b_results'][:3]],
            "metrics_b": report['metrics']['strategy_b']
        }
        comparison_report.append(comp_entry)

        print(f'\n  Strategy A (Raw Vector Search):')
        for (j, res) in enumerate(report['strategy_a_results'][:3]):
            score = res.get('cosine_score', 0)
            print(f"    {j + 1}. {res['source']:<25} cosine={score:.4f}")
        print(f'\n  Strategy B (AI-Enhanced: MultiQ + RRF + MMR + Context):')
        for (j, res) in enumerate(report['strategy_b_results'][:3]):
            conf = res.get('confidence_score', 0)
            rrf = res.get('rrf_score', 0)
            risk = res.get('hallucination_risk', 'n/a')
            ctx_ids = res.get('window_chunk_ids', [])
            print(f"    {j + 1}. {res['source']:<25} conf={conf:.4f}  rrf={rrf:.6f}  risk={risk}  context_chunks={len(ctx_ids)}")
        table = Benchmarker.format_comparison(report['metrics'], tq['query'])
        print(table)
    
    # Save Comparison Report to JSON file
    with open('evaluation/comparison_report.json', 'w') as f:
        json.dump(comparison_report, f, indent=2)
    
    # Calculate Summary Stats
    wins_a = sum(1 for m in all_metrics if not m['metrics']['improvement'])
    wins_b = sum(1 for m in all_metrics if m['metrics']['improvement'])
    
    summary_stats = {
        'total_queries': len(all_metrics),
        'wins_a': wins_a,
        'wins_b': wins_b,
        'win_rate_b': (wins_b / len(all_metrics) * 100),
        'avg_a_ndcg': sum(m['metrics']['strategy_a'].get('ndcg', 0) for m in all_metrics) / len(all_metrics),
        'avg_b_ndcg': sum(m['metrics']['strategy_b'].get('ndcg', 0) for m in all_metrics) / len(all_metrics),
        'avg_a_mrr': sum(m['metrics']['strategy_a'].get('mrr', 0) for m in all_metrics) / len(all_metrics),
        'avg_b_mrr': sum(m['metrics']['strategy_b'].get('mrr', 0) for m in all_metrics) / len(all_metrics),
        'avg_a_div': sum(m['metrics']['strategy_a'].get('diversity_score', 0) for m in all_metrics) / len(all_metrics),
        'avg_b_div': sum(m['metrics']['strategy_b'].get('diversity_score', 0) for m in all_metrics) / len(all_metrics),
        'avg_a_comp': sum(m['metrics']['strategy_a'].get('composite', 0) for m in all_metrics) / len(all_metrics),
        'avg_b_comp': sum(m['metrics']['strategy_b'].get('composite', 0) for m in all_metrics) / len(all_metrics),
        'avg_a_latency': sum(m['metrics']['strategy_a'].get('latency_ms', 0) for m in all_metrics) / len(all_metrics),
        'avg_b_latency': sum(m['metrics']['strategy_b'].get('latency_ms', 0) for m in all_metrics) / len(all_metrics),
    }

    print('\n' + '=' * 70)
    print('  AGGREGATE BENCHMARK SUMMARY')
    print('=' * 70)
    print(f'\n  Total Queries Tested:  {summary_stats["total_queries"]}')
    print(f'  Strategy A Wins:      {summary_stats["wins_a"]}')
    print(f'  Strategy B Wins:      {summary_stats["wins_b"]}')
    print(f'  Win Rate (B):         {summary_stats["win_rate_b"]:.0f}%')
    
    print(f"\n  {'Metric':<22} {'Avg Strategy A':>16} {'Avg Strategy B':>16}")
    print(f"  {'-' * 54}")
    print(f"  {'NDCG':<22} {summary_stats['avg_a_ndcg']:>16.4f} {summary_stats['avg_b_ndcg']:>16.4f}")
    print(f"  {'MRR':<22} {summary_stats['avg_a_mrr']:>16.4f} {summary_stats['avg_b_mrr']:>16.4f}")
    print(f"  {'Diversity':<22} {summary_stats['avg_a_div']:>16.4f} {summary_stats['avg_b_div']:>16.4f}")
    print(f"  {'Composite':<22} {summary_stats['avg_a_comp']:>16.4f} {summary_stats['avg_b_comp']:>16.4f}")
    
    # Generate HTML and Markdown Reports
    reporter = ReportGenerator()
    reporter.generate(all_metrics, summary_stats)
    reporter.generate_markdown(comparison_report)
    
    print(f"\n{'=' * 70}")
    print('  ENGINE EXECUTION COMPLETE')
    print(f"{'=' * 70}\n")



if __name__ == '__main__':
    main()

