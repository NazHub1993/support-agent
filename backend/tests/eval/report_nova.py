"""Render nova_results{tag}.json as a one-page HTML report (for screenshots and sharing).

    python tests/eval/report_nova.py --tag pinecone_v1   ->  tests/eval/nova_report_pinecone_v1.html
"""
import argparse
import html
import json
from pathlib import Path

HERE = Path(__file__).parent
THRESHOLD = 0.7
METRICS = [
    ("Contextual Recall", "Retriever: found all needed facts"),
    ("Contextual Precision", "Retriever: relevant chunks ranked first"),
    ("Answer Relevancy", "Generator: answers what was asked"),
    ("Faithfulness", "Generator: supported by sources"),
    ("Correctness", "Matches the reference answer"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    data = json.loads((HERE / f"nova_results{suffix}.json").read_text(encoding="utf-8"))
    s, rows = data["summary"], data["rows"]

    cards = ""
    for name, desc in METRICS:
        m = s["metrics"].get(name)
        if not m:
            continue
        good = m["mean"] >= THRESHOLD
        cards += (f'<div class="card"><div class="label">{name}</div>'
                  f'<div class="value {"good" if good else "warn"}">{m["mean"]:.3f}</div>'
                  f'<div class="bar"><span style="width:{m["mean"] * 100:.0f}%"></span></div>'
                  f'<div class="sub">{desc}<br>{m["pass_rate"] * 100:.0f}% of {m["n"]} cases ≥ {THRESHOLD}</div></div>')

    outcomes = "".join(f"<tr><td>{k}</td><td class='num'>{v}</td></tr>"
                       for k, v in s["by_expected_outcome"].items())

    weak = []
    for r in rows:
        if not r["outcome_ok"]:
            weak.append((r["id"], f"expected {r['expected_outcome']}, got {r['outcome']}", r["question"]))
        elif r.get("metrics"):
            low = [f"{k} {v:.2f}" for k, v in r["metrics"].items() if v is not None and v < THRESHOLD]
            if low:
                weak.append((r["id"], ", ".join(low), r["question"]))
    weak_rows = "".join(f"<tr><td>{html.escape(i)}</td><td>{html.escape(q)}</td><td>{html.escape(w)}</td></tr>"
                        for i, w, q in weak) or "<tr><td colspan=3>None</td></tr>"

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Nova eval {args.tag}</title>
<style>
body{{font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}}
main{{max-width:1100px;margin:0 auto;padding:28px}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;margin:28px 0 10px}}
.meta{{color:#5b6475}}
.kpis{{display:flex;gap:12px;margin-top:18px}}
.kpi{{background:#fff;border:1px solid #e3e6eb;border-radius:10px;padding:14px 18px;flex:1}}
.kpi b{{font-size:24px;display:block}}
.grid{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}}
.card{{background:#fff;border:1px solid #e3e6eb;border-radius:10px;padding:14px}}
.label{{font-weight:600}} .value{{font-size:28px;font-weight:700;margin:6px 0}}
.good{{color:#1a7f4b}} .warn{{color:#b35c00}}
.bar{{height:6px;background:#eceff3;border-radius:3px;overflow:hidden}}
.bar span{{display:block;height:100%;background:#4c6ef5}}
.sub{{color:#5b6475;font-size:12px;margin-top:8px}}
table{{border-collapse:collapse;width:100%;background:#fff;border:1px solid #e3e6eb;border-radius:10px;overflow:hidden}}
td,th{{padding:7px 10px;border-bottom:1px solid #eef0f3;text-align:left;vertical-align:top}}
th{{background:#fafbfc;font-weight:600}} .num{{text-align:right;font-variant-numeric:tabular-nums}}
</style></head><body><main>
<h1>Nova Retail support agent: evaluation</h1>
<div class="meta">Golden set: golden_master.json · {s['n_cases']} questions · judge: gpt-4o · threshold {THRESHOLD} · vector store: Pinecone hybrid (dense + sparse, RRF)</div>
<div class="kpis">
 <div class="kpi"><b>{s['outcome_correct']}</b>correct outcome (answer / escalate / decline / chitchat)</div>
 <div class="kpi"><b>{s['metrics'].get('Faithfulness', {}).get('mean', 0):.3f}</b>faithfulness (no hallucination)</div>
 <div class="kpi"><b>{s['errors']}</b>runtime errors</div>
</div>
<h2>Answer quality (DeepEval, {s['metrics'].get('Faithfulness', {}).get('n', 0)} answered questions)</h2>
<div class="grid">{cards}</div>
<h2>Outcome by question type</h2>
<table><tr><th>Expected outcome</th><th class="num">Correct</th></tr>{outcomes}</table>
<h2>Cases to look at ({len(weak)})</h2>
<table><tr><th>Id</th><th>Question</th><th>Problem</th></tr>{weak_rows}</table>
</main></body></html>"""
    out = HERE / f"nova_report{suffix}.html"
    out.write_text(page, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
