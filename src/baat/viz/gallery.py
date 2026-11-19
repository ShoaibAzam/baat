"""A self-contained HTML page of chart cards with Good / Bad / Unsure labelling.

Labels are kept in the browser (localStorage) while you review and can be
downloaded as a JSON file, e.g. to commit under ``experiments/labels/`` and
use for tuning detectors.
"""

import html
import json
from datetime import datetime, timezone

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"


def build_gallery(title: str, sections: dict, intro: str = "", card_width: int = 420) -> str:
    """``sections``: {heading: [(card_id, plotly_figure, caption_html), ...]}; ``card_width`` in px."""
    nav, body = [], []
    total = sum(len(v) for v in sections.values())
    for s_i, (heading, cards) in enumerate(sections.items()):
        anchor = f"s{s_i}"
        nav.append(f'<a href="#{anchor}">{html.escape(heading)} ({len(cards)})</a>')
        body.append(f'<h2 id="{anchor}">{html.escape(heading)} <span class="muted">({len(cards)})</span></h2>'
                    '<div class="grid">')
        for card_id, fig, caption in cards:
            chart = fig.to_html(full_html=False, include_plotlyjs=False,
                                config={"displayModeBar": False, "responsive": True})
            cid = html.escape(card_id)
            body.append(
                f'<div class="card" data-id="{cid}"><div class="cid">{cid}</div>{chart}'
                f'<div class="cap">{caption}</div><div class="btns">'
                f'<button data-v="good">Good</button><button data-v="bad">Bad</button>'
                f'<button data-v="unsure">Unsure</button></div></div>')
        body.append("</div>")
    page_key = json.dumps(title)
    created = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<script src="{PLOTLY_CDN}"></script>
<style>
:root {{ --bg:#111418; --card:#1b1f24; --text:#e6e6e6; --muted:#9aa4ae; --good:#2ecc71; --bad:#ff5252; --unsure:#ffb74d; }}
body {{ background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; margin:0 16px 40px; }}
header {{ position:sticky; top:0; background:var(--bg); padding:12px 0; z-index:5; border-bottom:1px solid #2a2f36; }}
h1 {{ font-size:20px; margin:4px 0; }} h2 {{ font-size:17px; margin:28px 0 10px; }}
.muted {{ color:var(--muted); font-weight:normal; }} nav a {{ color:#4dd0e1; margin-right:14px; font-size:14px; text-decoration:none; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(min({card_width}px,100%),1fr)); gap:14px; }}
.card {{ background:var(--card); border-radius:8px; padding:8px; border:2px solid transparent; }}
.card[data-label=good] {{ border-color:var(--good); }} .card[data-label=bad] {{ border-color:var(--bad); }} .card[data-label=unsure] {{ border-color:var(--unsure); }}
.cid {{ font-size:12px; color:var(--muted); }} .cap {{ font-size:13px; line-height:1.4; margin:4px 2px; }}
.btns button {{ background:#2a2f36; color:var(--text); border:0; border-radius:5px; padding:6px 12px; margin-right:6px; cursor:pointer; }}
.card[data-label=good] button[data-v=good] {{ background:var(--good); color:#111; }}
.card[data-label=bad] button[data-v=bad] {{ background:var(--bad); color:#111; }}
.card[data-label=unsure] button[data-v=unsure] {{ background:var(--unsure); color:#111; }}
#export {{ background:#4dd0e1; color:#111; border:0; border-radius:5px; padding:6px 12px; cursor:pointer; margin-left:10px; }}
@media (max-width:480px) {{ .grid {{ grid-template-columns:1fr; }} }}
</style></head><body>
<header><h1>{html.escape(title)}</h1>
<div class="muted">Labelled: <span id="count">0</span>/{total}<button id="export">Download labels</button></div></header>
<p class="muted">{intro} Generated {created}. {total} detections.</p>
<nav>{' '.join(nav)}</nav>
{''.join(body)}
<script>
const PAGE = {page_key};
const KEY = "baat-labels:" + PAGE;
let labels = {{}};
try {{ labels = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ labels = {{}}; }}
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(labels)); }} catch (e) {{}} }}
function paint() {{
  document.querySelectorAll(".card").forEach(c => {{
    const v = labels[c.dataset.id]; if (v) c.dataset.label = v; else delete c.dataset.label; }});
  document.getElementById("count").textContent = Object.keys(labels).length;
}}
document.querySelectorAll(".card button").forEach(b => b.addEventListener("click", e => {{
  const id = b.closest(".card").dataset.id, v = b.dataset.v;
  if (labels[id] === v) delete labels[id]; else labels[id] = v;
  save(); paint();
}}));
document.getElementById("export").addEventListener("click", () => {{
  const blob = new Blob([JSON.stringify({{page: PAGE, exported: new Date().toISOString(), labels}}, null, 2)],
                        {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = PAGE.replace(/[^a-z0-9]+/gi, "-").toLowerCase() + "-labels.json"; a.click();
}});
paint();
</script></body></html>"""
