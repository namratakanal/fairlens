"""Generate dashboard.html from reports/*.csv (Python builds the page;
JavaScript in the page is presentation/editing only: Edit, Save to
browser storage, Export CSV, Reset)."""
import html
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

TABLES = [
    ("Model summary", "model_summary.csv"),
    ("Fairness gaps (flag > 0.10)", "fairness_gaps.csv"),
    ("Fairness by group", "fairness_by_group.csv"),
    ("Subgroup performance", "subgroup_performance.csv"),
    ("SHAP importance (top 15)", "shap_importance.csv"),
    ("LIME local explanations", "lime_examples.csv"),
    ("Data quality", "data_quality.csv"),
    ("EU AI Act risk mapping", "eu_ai_act_risk_mapping.csv"),
]
CHARTS = [("ROC curves", "assets/roc_curves.png"),
          ("Fairness by group", "assets/fairness_by_group.png"),
          ("SHAP global importance", "assets/shap_importance.png"),
          ("LIME example", "assets/lime_example.png"),
          ("Data-quality outliers", "assets/data_quality_outliers.png")]


def table_html(title: str, filename: str) -> str:
    df = pd.read_csv(REPORTS / filename)
    if filename == "shap_importance.csv":
        df = df.head(15)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = ""
    for _, row in df.iterrows():
        cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in row)
        body += f"<tr>{cells}</tr>\n"
    tid = filename.replace(".csv", "")
    return f"""<section class="card">
<h2>{html.escape(title)}</h2>
<div class="toolbar">
<button onclick="toggleEdit('{tid}')">Edit</button>
<button onclick="saveTable('{tid}')">Save</button>
<button onclick="exportCsv('{tid}')">Export CSV</button>
<button onclick="resetTable('{tid}')">Reset</button>
</div>
<div class="scroll"><table id="{tid}"><thead><tr>{head}</tr></thead>
<tbody>{body}</tbody></table></div></section>"""


def main():
    summary = pd.read_csv(REPORTS / "model_summary.csv")
    best = summary.sort_values("roc_auc", ascending=False).iloc[0]
    gaps = pd.read_csv(REPORTS / "fairness_gaps.csv")
    flagged = ", ".join(gaps.loc[gaps["flag_over_0_10"], "attribute"]) or "none"
    kpis = [("Dataset", "1,000 German Credit rows"),
            ("Audited model", str(best["model"])),
            ("Accuracy", f"{best['accuracy']:.3f}"),
            ("ROC-AUC", f"{best['roc_auc']:.3f}"),
            ("Fairness flags >0.10", flagged),
            ("EU AI Act", "High-risk, Annex III 5(b)")]
    kpi_html = "".join(
        f'<div class="kpi"><span>{html.escape(k)}</span>'
        f"<strong>{html.escape(v)}</strong></div>" for k, v in kpis)
    charts = "".join(
        f'<section class="card"><h2>{html.escape(t)}</h2>'
        f'<img src="{src}" alt="{html.escape(t)}"></section>'
        for t, src in CHARTS)
    tables = "\n".join(table_html(t, f) for t, f in TABLES)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EU AI Act Model Audit — German Credit</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;font-family:Arial,Helvetica,sans-serif;
background:#EEF3F8;color:#10233B}}
header{{background:#0B2C4A;color:#fff;padding:28px 32px}}
header h1{{margin:0 0 8px;font-size:30px}} header p{{margin:0;color:#CFE3F5}}
main{{max-width:1180px;margin:0 auto;padding:24px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
gap:14px;margin-bottom:20px}}
.kpi{{background:#fff;border-top:6px solid #009E8C;border-radius:10px;
padding:16px;box-shadow:0 2px 8px rgba(11,44,74,.15)}}
.kpi:nth-child(2){{border-color:#E86A17}}.kpi:nth-child(3){{border-color:#C2187A}}
.kpi:nth-child(4){{border-color:#5B5BD6}}.kpi:nth-child(5){{border-color:#B58900}}
.kpi span{{display:block;color:#44586E;font-size:13px;text-transform:uppercase}}
.kpi strong{{font-size:19px;color:#0B2C4A}}
.card{{background:#fff;border-radius:10px;padding:20px;margin-bottom:20px;
box-shadow:0 2px 8px rgba(11,44,74,.15)}}
.card h2{{margin:0 0 14px;color:#0B2C4A;border-left:6px solid #E86A17;padding-left:10px}}
img{{max-width:100%;height:auto;display:block;margin:0 auto}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px}}
th{{background:#0B2C4A;color:#fff;padding:9px;text-align:left;white-space:nowrap}}
td{{padding:8px 9px;border-bottom:1px solid #D7E2EE;vertical-align:top}}
tr:nth-child(even) td{{background:#F2F7FC}}
table.editing td{{background:#FFF7DB;outline:1px dashed #B58900}}
.toolbar{{margin-bottom:12px;display:flex;gap:8px;flex-wrap:wrap}}
button{{background:#009E8C;color:#fff;border:0;border-radius:6px;
padding:8px 16px;font-weight:bold;cursor:pointer}}
button:nth-child(2){{background:#0B2C4A}}button:nth-child(3){{background:#C2187A}}
button:nth-child(4){{background:#E86A17}}
footer{{text-align:center;color:#44586E;padding:10px 20px 30px}}
</style></head><body>
<header><h1>EU AI Act Model Audit — German Credit</h1>
<p>Transparency, fairness (sex / age / foreign worker), SHAP + LIME evidence.
Educational tool, not legal advice. Tables are editable: Edit, Save (browser),
Export CSV, Reset.</p></header>
<main><div class="kpis">{kpi_html}</div>
{charts}
{tables}
</main>
<footer>Namrata Kanal — MSc Data Science, QA + Explainable AI.
Reports: reports/transparency_report.md and reports/*.csv</footer>
<script>
// Presentation/editing only. All audit computation happens in Python.
const originals = {{}};
document.querySelectorAll('table').forEach(t => {{
  originals[t.id] = t.innerHTML;
  const saved = localStorage.getItem('audit-' + t.id);
  if (saved) t.innerHTML = saved;
}});
function toggleEdit(id) {{
  const t = document.getElementById(id);
  const on = t.classList.toggle('editing');
  t.querySelectorAll('td').forEach(c => c.contentEditable = on);
}}
function saveTable(id) {{
  const t = document.getElementById(id);
  localStorage.setItem('audit-' + id, t.innerHTML);
  t.classList.remove('editing');
  t.querySelectorAll('td').forEach(c => c.contentEditable = false);
  alert('Saved in this browser.');
}}
function resetTable(id) {{
  const t = document.getElementById(id);
  t.innerHTML = originals[id];
  localStorage.removeItem('audit-' + id);
}}
function exportCsv(id) {{
  const rows = [...document.getElementById(id).rows].map(r =>
    [...r.cells].map(c => '"' + c.innerText.replaceAll('"', '""') + '"').join(','));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows.join('\\n')], {{type: 'text/csv'}}));
  a.download = id + '.csv'; a.click(); URL.revokeObjectURL(a.href);
}}
</script></body></html>"""
    out = ROOT / "dashboard.html"
    out.write_text(page, encoding="utf-8")
    print("Wrote", out)


if __name__ == "__main__":
    main()
