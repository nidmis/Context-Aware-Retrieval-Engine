import json
import os
from datetime import datetime

class ReportGenerator:
    def __init__(self, output_path: str = "benchmark_report.html"):
        self.output_path = output_path

    def generate(self, all_metrics: list[dict], summary_stats: dict):
        """
        Generates a beautiful HTML benchmark report.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Prepare data for Chart.js
        labels = [m['query'][:30] + "..." if len(m['query']) > 30 else m['query'] for m in all_metrics]
        a_composite = [m['metrics']['strategy_a'].get('composite', 0) for m in all_metrics]
        b_composite = [m['metrics']['strategy_b'].get('composite', 0) for m in all_metrics]
        
        avg_metrics_labels = ["NDCG", "MRR", "Diversity", "Composite"]
        avg_a = [summary_stats['avg_a_ndcg'], summary_stats['avg_a_mrr'], summary_stats['avg_a_div'], summary_stats['avg_a_comp']]
        avg_b = [summary_stats['avg_b_ndcg'], summary_stats['avg_b_mrr'], summary_stats['avg_b_div'], summary_stats['avg_b_comp']]

        html_template = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAG Engine Benchmark Report</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-color: #0f172a;
            --card-bg: rgba(30, 41, 59, 0.7);
            --accent-color: #38bdf8;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --success: #22c55e;
            --danger: #ef4444;
            --border: rgba(255, 255, 255, 0.1);
        }}

        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Inter', sans-serif;
        }}

        body {{
            background-color: var(--bg-color);
            color: var(--text-primary);
            padding: 40px 20px;
            line-height: 1.6;
            background: radial-gradient(circle at top right, #1e293b, #0f172a);
            min-height: 100vh;
        }}

        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}

        header {{
            text-align: center;
            margin-bottom: 60px;
        }}

        h1 {{
            font-size: 3rem;
            font-weight: 700;
            margin-bottom: 10px;
            background: linear-gradient(to right, #38bdf8, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        .timestamp {{
            color: var(--text-secondary);
            font-size: 0.9rem;
        }}

        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}

        .card {{
            background: var(--card-bg);
            backdrop-filter: blur(10px);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 24px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
            transition: transform 0.3s ease;
        }}

        .card:hover {{
            transform: translateY(-5px);
        }}

        .card-title {{
            color: var(--text-secondary);
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 8px;
        }}

        .card-value {{
            font-size: 2.5rem;
            font-weight: 700;
        }}

        .charts-row {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 40px;
        }}

        @media (max-width: 900px) {{
            .charts-row {{
                grid-template-columns: 1fr;
            }}
        }}

        .chart-container {{
            background: var(--card-bg);
            border-radius: 16px;
            padding: 24px;
            border: 1px solid var(--border);
        }}

        .table-container {{
            background: var(--card-bg);
            border-radius: 16px;
            padding: 24px;
            border: 1px solid var(--border);
            overflow-x: auto;
        }}

        h2 {{
            margin-bottom: 20px;
            font-size: 1.5rem;
            color: var(--accent-color);
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
        }}

        th {{
            text-align: left;
            color: var(--text-secondary);
            font-weight: 600;
            padding: 12px;
            border-bottom: 1px solid var(--border);
        }}

        td {{
            padding: 16px 12px;
            border-bottom: 1px solid var(--border);
        }}

        .winner-tag {{
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 700;
        }}

        .winner-a {{ background: #1e3a8a; color: #60a5fa; }}
        .winner-b {{ background: #064e3b; color: #34d399; }}

        .metrics-subtable {{
            font-size: 0.8rem;
            color: var(--text-secondary);
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>RAG Engine Benchmark</h1>
        </header>

        <div class="summary-grid">
            <div class="card">
                <div class="card-title">Total Queries</div>
                <div class="card-value">{summary_stats['total_queries']}</div>
            </div>
            <div class="card">
                <div class="card-title">Strategy B Win Rate</div>
                <div class="card-value" style="color: var(--success)">{summary_stats['win_rate_b']:.0f}%</div>
            </div>
            <div class="card">
                <div class="card-title">Avg Composite B</div>
                <div class="card-value">{summary_stats['avg_b_comp']:.4f}</div>
            </div>
            <div class="card">
                <div class="card-title">Avg Latency B</div>
                <div class="card-value">{summary_stats['avg_b_latency']:.1f}ms</div>
            </div>
        </div>

        <div class="card" style="margin-bottom: 40px;">
            <h2>Strategy Definitions & Differences</h2>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 40px;">
                <div>
                    <h3 style="color: var(--accent-color); margin-bottom: 10px;">Strategy A: Baseline</h3>
                    <p style="color: var(--text-secondary); font-size: 0.9rem;">
                        A raw vector search approach that computes direct embeddings of the user query. 
                        It retrieves the top-K chunks based on pure cosine similarity without any query 
                        preprocessing or result diversification.
                    </p>
                </div>
                <div>
                    <h3 style="color: #818cf8; margin-bottom: 10px;">Strategy B: AI-Enhanced</h3>
                    <p style="color: var(--text-secondary); font-size: 0.9rem;">
                        An advanced multi-stage pipeline that includes:
                        <ul style="margin-left: 20px; margin-top: 10px;">
                            <li><b>Multi-Query Decomposition:</b> Splits query into sub-tasks.</li>
                            <li><b>Query Expansion:</b> Adds synonyms to handle vocabulary mismatch.</li>
                            <li><b>RRF Fusion:</b> Merges vector and keyword signals.</li>
                            <li><b>MMR:</b> Ensures diverse, non-redundant results.</li>
                        </ul>
                    </p>
                </div>
            </div>
        </div>

        <div class="charts-row">
            <div class="chart-container">
                <h2>Strategy Comparison (Composite Score)</h2>
                <canvas id="compositeChart"></canvas>
            </div>
            <div class="chart-container">
                <h2>Average Metrics Profile</h2>
                <canvas id="avgMetricsChart"></canvas>
            </div>
        </div>

        <div class="table-container">
            <h2>Detailed Results</h2>
            <table>
                <thead>
                    <tr>
                        <th>Query</th>
                        <th>Strategy A (Composite)</th>
                        <th>Strategy B (Composite)</th>
                        <th>Winner</th>
                        <th>Details</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join([f'''
                    <tr>
                        <td>{m['query']}</td>
                        <td>{m['metrics']['strategy_a']['composite']:.4f}</td>
                        <td>{m['metrics']['strategy_b']['composite']:.4f}</td>
                        <td><span class="winner-tag {'winner-b' if m['metrics']['improvement'] else 'winner-a'}">{'STRATEGY B' if m['metrics']['improvement'] else 'STRATEGY A'}</span></td>
                        <td>
                            <div class="metrics-subtable">
                                NDCG: {m['metrics']['strategy_b']['ndcg']:.2f} | MRR: {m['metrics']['strategy_b']['mrr']:.2f}
                            </div>
                        </td>
                    </tr>
                    ''' for m in all_metrics])}
                </tbody>
            </table>
        </div>
    </div>

    <script>
        const ctx1 = document.getElementById('compositeChart').getContext('2d');
        new Chart(ctx1, {{
            type: 'bar',
            data: {{
                labels: {json.dumps(labels)},
                datasets: [
                    {{
                        label: 'Strategy A',
                        data: {json.dumps(a_composite)},
                        backgroundColor: 'rgba(56, 189, 248, 0.5)',
                        borderColor: 'rgba(56, 189, 248, 1)',
                        borderWidth: 1
                    }},
                    {{
                        label: 'Strategy B',
                        data: {json.dumps(b_composite)},
                        backgroundColor: 'rgba(129, 140, 248, 0.5)',
                        borderColor: 'rgba(129, 140, 248, 1)',
                        borderWidth: 1
                    }}
                ]
            }},
            options: {{
                responsive: true,
                scales: {{
                    y: {{ beginAtZero: true, grid: {{ color: 'rgba(255,255,255,0.05)' }} }},
                    x: {{ grid: {{ display: false }} }}
                }},
                plugins: {{
                    legend: {{ labels: {{ color: '#f8fafc' }} }}
                }}
            }}
        }});

        const ctx2 = document.getElementById('avgMetricsChart').getContext('2d');
        new Chart(ctx2, {{
            type: 'radar',
            data: {{
                labels: {json.dumps(avg_metrics_labels)},
                datasets: [
                    {{
                        label: 'Strategy A',
                        data: {json.dumps(avg_a)},
                        backgroundColor: 'rgba(56, 189, 248, 0.2)',
                        borderColor: 'rgba(56, 189, 248, 1)',
                        pointBackgroundColor: 'rgba(56, 189, 248, 1)'
                    }},
                    {{
                        label: 'Strategy B',
                        data: {json.dumps(avg_b)},
                        backgroundColor: 'rgba(129, 140, 248, 0.2)',
                        borderColor: 'rgba(129, 140, 248, 1)',
                        pointBackgroundColor: 'rgba(129, 140, 248, 1)'
                    }}
                ]
            }},
            options: {{
                responsive: true,
                scales: {{
                    r: {{
                        angleLines: {{ color: 'rgba(255,255,255,0.1)' }},
                        grid: {{ color: 'rgba(255,255,255,0.1)' }},
                        pointLabels: {{ color: '#94a3b8' }},
                        ticks: {{ display: false, backdropColor: 'transparent' }}
                    }}
                }},
                plugins: {{
                    legend: {{ labels: {{ color: '#f8fafc' }} }}
                }}
            }}
        }});
    </script>
</body>
</html>
        """
        
        with open(self.output_path, "w", encoding="utf-8") as f:
            f.write(html_template)
        
        print(f"  [OK] Benchmark Report generated: {self.output_path}")
        return self.output_path

    def generate_markdown(self, comparison_data: list[dict], output_path: str = "retrieval_benchmark.md"):
        """
        Generates a markdown comparison report (Dev Evidence).
        """
        lines = []
        lines.append("# Retrieval Benchmark: Strategy A vs Strategy B")
        lines.append("\nThis report provides evidence of retrieval performance across complex queries.")
        lines.append("\n## Comparison Table")
        lines.append("\n| Query | Strategy A (Baseline) | Strategy B (AI-Enhanced) | NDCG (B) | Composite (B) |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        
        for entry in comparison_data:
            q = entry['query']
            a_results = ", ".join(entry['strategy_a'])
            b_results = ", ".join(entry['strategy_b'])
            ndcg = entry['metrics_b'].get('ndcg', 0)
            comp = entry['metrics_b'].get('composite', 0)
            lines.append(f"| {q} | {a_results} | {b_results} | {ndcg:.4f} | {comp:.4f} |")
        
        lines.append("\n## Strategy Definitions")
        lines.append("- **Strategy A**: Raw Vector Search using direct sentence embeddings.")
        lines.append("- **Strategy B**: AI-Enhanced pipeline including Multi-Query decomposition, expansion, and RRF fusion.")
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        
        print(f"  [OK] Markdown Benchmark Evidence generated: {output_path}")
