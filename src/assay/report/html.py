"""Self-contained HTML report: one file, no network, light and dark. Adapted from plumb.

Status colors always travel with an icon and a word, never color alone. The report JSON is
embedded for other tools.
"""

from __future__ import annotations

import json
from html import escape
from typing import Any

from assay.audits import percent

CSS = """.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f4;--line:#e4e4e0;
--text-primary:#191919;--text-secondary:#666;--good:#0aac23;--warning:#fbb315;
--critical:#dc3c3d;--good-text:#006c10;--warning-text:#8a5a00;--critical-text:#b3261e;
--accent:#257de0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
background:var(--surface-1);color:var(--text-primary);margin:0}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{
color-scheme:dark;--surface-1:#191919;--surface-2:#222;--line:#333;--text-primary:#efefef;
--text-secondary:#9c9c9c;--good-text:#5fd36f;--warning-text:#fbb315;--critical-text:#f28b82;
--accent:#338ced}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222;
--line:#333;--text-primary:#efefef;--text-secondary:#9c9c9c;--good-text:#5fd36f;
--warning-text:#fbb315;--critical-text:#f28b82;--accent:#338ced}
.wrap{max-width:1040px;margin:0 auto;padding:32px 24px 64px}
header .meta{color:var(--text-secondary);font-size:13px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:18px;margin:40px 0 4px}
h3{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--text-secondary);
margin:22px 0 6px}
.muted{color:var(--text-secondary)}
.summary{display:grid;grid-template-columns:minmax(220px,300px) 1fr;gap:32px;margin-top:24px;
padding:24px;background:var(--surface-2);border-radius:12px}
@media (max-width:720px){.summary{grid-template-columns:1fr}}
.hero .label{font-size:13px;color:var(--text-secondary)}
.hero .fig{font-size:40px;font-weight:650;line-height:1.05;margin:4px 0}
.hero .fig small{font-size:20px;font-weight:500;color:var(--text-secondary)}
.hero .band{font-size:14px}
.meters{display:grid;gap:10px;align-content:start}
.meter{display:grid;grid-template-columns:170px 1fr 44px 92px;gap:12px;align-items:center;
text-decoration:none;color:inherit}
.meter .name{font-weight:550;font-size:14px}
.meter .sub{display:block;font-size:12px;color:var(--text-secondary);font-weight:400}
.track{height:8px;border-radius:4px;overflow:hidden}
.track>span{display:block;height:100%;border-radius:4px}
.meter .num{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
@media (max-width:720px){.meter{grid-template-columns:1fr 44px 92px}.meter .track{grid-column:1/-1;
grid-row:2}}
.st{font-size:12px;font-weight:600;white-space:nowrap}
.st.good{color:var(--good-text)}.st.warning{color:var(--warning-text)}
.st.critical{color:var(--critical-text)}.st.none{color:var(--text-secondary)}
details.audit{border-top:1px solid var(--line)}
details.audit>summary{list-style:none;cursor:pointer;display:grid;
grid-template-columns:22px 1fr auto;gap:10px;padding:10px 4px;align-items:baseline}
details.audit>summary::-webkit-details-marker{display:none}
details.audit>summary:hover{background:var(--surface-2)}
details.audit[open]>summary{background:var(--surface-2)}
.ico{font-size:13px;text-align:center}
.ico.good{color:var(--good)}.ico.warning{color:var(--warning)}.ico.critical{color:var(--critical)}
.ico.none{color:var(--text-secondary)}
.t{font-weight:500}.dv{color:var(--text-secondary);font-size:13px;margin-left:8px}
.chip{font-size:12px;padding:1px 8px;border-radius:10px;border:1px solid var(--line);
white-space:nowrap;color:var(--text-secondary)}
.body{padding:4px 4px 16px 36px;font-size:14px}
.refs{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.warn{color:var(--warning-text);font-size:13px;margin:6px 0}
table{border-collapse:collapse;width:100%;margin-top:10px;font-size:13px}
th{text-align:left;font-weight:600;color:var(--text-secondary);border-bottom:1px solid var(--line);
padding:4px 8px}
td{padding:4px 8px;border-bottom:1px solid var(--line);vertical-align:top}
td.n{text-align:right;font-variant-numeric:tabular-nums}
code{font:12px ui-monospace,SFMono-Regular,Menlo,monospace}
footer{margin-top:48px;font-size:12px;color:var(--text-secondary)}
.toggle{float:right;font:inherit;font-size:12px;background:none;border:1px solid var(--line);
color:var(--text-secondary);border-radius:6px;padding:2px 8px;cursor:pointer}
.box{margin-top:16px;padding:12px 16px;border-radius:8px;border:1px solid var(--line)}
.scroll{overflow-x:auto}.meters h3{margin:8px 0 0}.meters h3:first-child{margin-top:0}
.counts{display:flex;gap:24px;margin-top:16px}.counts b{display:block;font-size:24px}
.counts span{font-size:13px;color:var(--text-secondary)}
.chip.measured{border-color:var(--text-primary);color:var(--text-primary)}
.chip.heuristic{border-style:dashed}
td.ev{color:var(--text-secondary);overflow-wrap:anywhere;min-width:220px}
.within td{opacity:.6}.scroll td:nth-child(2){min-width:180px}
.first ol{margin:8px 0 0;padding-left:22px}.first li{margin:0 0 10px}.first a{color:inherit}
"""

JS = """
document.querySelector('.toggle').addEventListener('click',()=>{const r=document.documentElement;
const dark=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
r.dataset.theme=dark?'light':'dark'});
const open=()=>{const d=location.hash&&document.getElementById(location.hash.slice(1));
if(d&&d.tagName==='DETAILS'){d.open=true;d.scrollIntoView()}};
addEventListener('hashchange',open);open();
"""

BUCKETS = ["Errors", "Needs attention", "Needs a person", "Passed", "For information",
           "Not applicable"]
SOURCES = """<p>Leakage follows <a href="https://doi.org/10.1016/j.patter.2023.100804">Kapoor and
Narayanan (2023)</a>, and the rows to recheck come from <a
href="https://arxiv.org/abs/1911.00068">confident learning</a> (Northcutt et al., 2021). The six
data quality dimensions are the <a
href="https://www.gov.uk/government/publications/the-government-data-quality-framework">UK
Government Data Quality Framework</a>'s, as defined by DAMA UK. Documentation follows <a
href="https://arxiv.org/abs/1803.09010">Datasheets for Datasets</a> and <a
href="https://docs.mlcommons.org/croissant/docs/croissant-spec.html">Croissant</a>. The checks,
thresholds and weights are assay's own.</p>"""


def points(score: float | None) -> str:
    """A score out of 100. Only a perfect one shows as 100, so rounding never hides a finding."""
    return "–" if score is None else "100" if score >= 1 else str(min(99, round(score * 100)))


def status(score: float | None) -> tuple[str, str, str]:
    """(css class, icon, word). It agrees with the rounded number shown beside it."""
    if score is None:
        return "none", "–", "Not scored"
    score = round(score * 100) / 100
    if score >= 0.9:
        return "good", "●", "Pass"
    return ("warning", "■", "Review") if score >= 0.5 else ("critical", "▲", "Fail")


def audit_status(score: float) -> tuple[str, str, str]:
    """Stricter than a category: anything found outside tolerance means someone should look."""
    if score >= 1:
        return "good", "●", "Pass"
    return ("warning", "■", "Review") if score >= 0.5 else ("critical", "▲", "Fail")


def _audit_status(a: dict[str, Any]) -> tuple[str, str, str]:
    return {"error": ("critical", "!", "Error"), "manual": ("none", "?", "Needs a person"),
            "informative": ("none", "i", "Info"),
            "notApplicable": ("none", "–", "Not applicable"),
            }.get(a["scoreDisplayMode"]) or audit_status(a["score"])


def share_text(f: dict[str, Any]) -> str:
    """Findings about a whole column or file have no share worth printing."""
    return "" if f["share"] >= 1 and f["rows"] is None else percent(f["share"])


def _chip(basis: str | None) -> str:
    return f'<span class="chip {escape(basis)}">{escape(basis)}</span>' if basis else ""


def _table(heads: list[str], rows: list[str]) -> str:
    th = "".join(f"<th>{escape(h)}</th>" for h in heads)
    return (f'<div class="scroll"><table><thead><tr>{th}</tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table></div>")


def _findings(a: dict[str, Any]) -> str:
    if not a["findings"]:
        return ""
    rows = []
    for f in a["findings"][:50]:
        where = ".".join(x for x in (f["table"], f["column"]) if x)
        count = "" if f["rows"] is None else f"{f['rows']:,}"
        share = share_text(f)
        dim = ' class="within"' if f["score"] >= 1 else ""
        rows.append(f"<tr{dim}><td><code>{escape(where)}</code></td><td>{escape(f['what'])}</td>"
                    f'<td class="n">{share}</td><td class="n">{count}</td>'
                    f'<td>{_chip(f["basis"])}</td><td class="ev">{escape(f["examples"])}</td></tr>')
    more = len(a["findings"]) - 50
    return _table(["Where", "Finding", "Share", "Rows", "Basis", "Evidence"], rows) + \
        (f'<p class="muted">{more} more in the JSON report.</p>' if more > 0 else "")


def _audit(a: dict[str, Any], weight: int) -> str:
    cls, ico, word = _audit_status(a)
    score = "" if a["score"] is None else f" {points(a['score'])}"
    tol = a["tolerance"]
    how = f" Scores 1 at {percent(tol[0])} or less, 0 at {percent(tol[1])} or more." if tol else ""
    extra = "".join(f'<p class="muted">{escape(n)}</p>'
                    for n in [a["explanation"], *a["notes"]] if n)
    accepted = "".join(
        f'<p class="muted">Accepted: {escape(f["table"])}.{escape(f["column"])}, '
        f'{escape(f["what"])}. Reason: {escape(f["reason"])}</p>' for f in a["accepted"])
    fix = f'<p><b>What to do:</b> {escape(a["fix"])}</p>' \
        if a["fix"] and a["score"] is not None and a["score"] < 1 else ""
    return (f'<details class="audit" id="{escape(a["id"])}"><summary>'
            f'<span class="ico {cls}" aria-label="{escape(word)}">{ico}</span>'
            f'<span><span class="t">{escape(a["title"])}</span>'
            f'<span class="dv">{escape(a["displayValue"])}</span></span>'
            f'<span>{_chip(a["basis"])} <span class="st {cls}">{word}{score}</span></span></summary>'
            f'<div class="body"><p>{escape(a["description"])}'
            f'<span class="muted">{how} Weight {weight}. <code>{escape(a["id"])}</code></span></p>'
            f"{_findings(a)}{fix}{extra}{accepted}</div></details>")


def _bucket(a: dict[str, Any]) -> int:
    if a["scoreDisplayMode"] == "numeric":
        return 3 if a["score"] >= 1 else 1
    return {"error": 0, "manual": 2, "informative": 4, "notApplicable": 5}[a["scoreDisplayMode"]]


def _category(report: dict[str, Any], cat: dict[str, Any]) -> str:
    cls, ico, _ = status(cat["score"])
    score = "not scored" if cat["score"] is None else points(cat["score"])
    out = [f'<h2 id="cat-{cat["id"]}">{escape(cat["title"])} '
           + f'<span class="st {cls}">{ico} {score}</span></h2>'
           + f'<p class="muted">{escape(cat["description"])}</p>']
    refs = [(report["audits"][r["id"]], r["weight"]) for r in cat["auditRefs"]]
    for i, title in enumerate(BUCKETS):
        group = [(a, w) for a, w in refs if _bucket(a) == i]
        if group:
            out.append(f"<h3>{title}</h3>")
            out += [_audit(a, w) for a, w in sorted(group, key=lambda x: x[0]["score"] or 0)]
    return "".join(out)


def _meter(cat: dict[str, Any]) -> str:
    cls, ico, word = status(cat["score"])
    color = {"none": "var(--line)"}.get(cls, f"var(--{cls})")
    pct = 0 if cat["score"] is None else round(cat["score"] * 100)
    return (f'<a class="meter" href="#cat-{cat["id"]}"><span class="name">{escape(cat["title"])}'
            f'</span><div class="track" style="background:color-mix(in srgb,{color} 18%,'
            f'transparent)"><span style="width:{pct}%;background:{color}"></span></div>'
            f'<span class="num">{points(cat["score"])}</span>'
            f'<span class="st {cls}">{ico} {word}</span></a>')


def _first(items: list[dict[str, Any]]) -> str:
    if not items:
        return ""
    rows = "".join(f'<li><a href="#{escape(i["id"])}"><b>{escape(i["title"])}</b></a> '
                   f'{_chip(i["basis"])}<br>{escape(i["found"])}<br>'
                   f'<span class="muted">{escape(i["fix"])}</span></li>' for i in items)
    return f'<div class="box first"><b>Fix first</b><ol>{rows}</ol></div>'


def _budget(b: dict[str, Any] | None) -> str:
    if not b:
        return ""
    cls, word = ("good", "● Budget passed") if b["passed"] else ("critical", "▲ Budget failed")
    rows = []
    for r in b["assertions"]:
        c, i = ("good", "●") if r["passed"] else \
            ("warning", "■") if r["level"] == "warn" else ("critical", "▲")
        rows.append(f'<tr><td class="ico {c}">{i}</td><td><code>{escape(r["assertion"])}</code></td>'
                    f"<td>{escape(str(r['expected']))}</td><td>{escape(str(r['actual']))}</td></tr>")
    return (f'<div class="box"><span class="st {cls}">{word}</span> <span class="muted">'
            f'{b["failed"]} failed, {b["warned"]} warned</span>'
            f'{_table(["", "Assertion", "Expected", "Actual"], rows)}</div>')


def render(report: dict[str, Any]) -> str:
    cats, m = report["categories"], report["summary"]
    weakest = " and ".join(cats[k]["title"] for k in m["weakest"][:2]) or "Nothing scored"
    low = m["weakestScore"]
    cls, ico, word = status(low)
    rows = [f"<tr><td><code>{escape(t['name'])}</code></td><td class='n'>{t['rows']:,}</td>"
            f"<td class='n'>{t['columns']}</td>"
            + "".join(f"<td>{escape(t[k]) or '–'}</td>" for k in ("key", "time", "label", "split"))
            + "</tr>" for t in report["tables"]]
    meters = "".join(
        f"<h3>{title}</h3>" + "".join(_meter(c) for c in cats.values() if c["part"] == part)
        for part, title in [("learning", "Fit for machine learning"),
                            ("dimensions", "Data quality dimensions (DAMA UK)"),
                            ("use", "Use by others")])
    warnings = "".join(f'<div class="warn">■ {escape(w)}</div>' for w in report["runWarnings"])
    data = json.dumps(report).replace("</", "<\\/")
    name = escape(report["target"])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>assay · {name}</title><style>{CSS}</style></head>
<body class="viz-root"><div class="wrap">
<header><button class="toggle" type="button">Light / dark</button>
<h1>assay report · {name}</h1>
<div class="meta">assay {escape(report["assayVersion"])} · {escape(report["fetchTime"])} ·
{report["timing"]["total"]:.1f}s</div></header>
<section class="summary"><div class="hero"><div class="label">Weakest category</div>
<div class="fig">{escape(weakest)}</div>
<div class="st {cls}">{ico} {word}{"" if low is None else f" {points(low)}"}</div>
<div class="counts"><span><b>{m["measured"]}</b>measured findings</span>
<span><b>{m["heuristic"]}</b>heuristic, to review</span></div>
<p class="muted" style="font-size:13px">Measured: a fact about the data. Heuristic: the count is
a fact, that it is a problem is a guess, so it never scores below 50. There is no overall score:
the published framework gives no way to add dimensions up.</p></div>
<div class="meters">{meters}</div></section>
{warnings}{_first(report["fixFirst"])}{_budget(report["budget"])}
<div class="box"><b>What assay took this to be</b>
{_table(["Table", "Rows", "Columns", "Key", "Time", "Label", "Split"], rows)}
<p class="muted" style="font-size:13px">Fix a wrong guess in assay.toml; the checks rest on these.
</p></div>
{"".join(_category(report, c) for c in cats.values())}
<footer>{SOURCES}</footer></div>
<script type="application/json" id="assay-report">{data}</script>
<script>{JS}</script></body></html>"""
