"""Markdown report: short enough for a PR comment or a CI job summary."""

from __future__ import annotations

from typing import Any

from assay.report.html import points, share_text, status


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render(report: dict[str, Any]) -> str:
    m = report["summary"]
    out = [f"# assay report · `{report['target']}`", "",
           (f"**{m['measured']} measured findings, {m['heuristic']} heuristic ones to review.** "
            "Measured is a fact about the data; heuristic is a guess that it is a problem."), "",
           "| Category | Score | |", "| --- | ---: | --- |"]
    for c in report["categories"].values():
        _, icon, word = status(c["score"])
        out.append(f"| {c['title']} | {points(c['score'])} | {icon} {word} |")
    if report["fixFirst"]:
        out += ["", "## Fix first", ""]
        out += [f"{i}. **{x['title']}.** {_cell(x['found'])}. {x['fix']}"
                for i, x in enumerate(report["fixFirst"], 1)]
    audits = report["audits"].values()
    failing = sorted((a for a in audits if a["score"] is not None and a["score"] < 1),
                     key=lambda a: a["score"])
    if failing:
        out += ["", "## Findings", ""]
    for a in failing:
        out.append(f"- **{a['title']}** ({points(a['score'])}, `{a['id']}`)")
        items = [f for f in a["findings"] if f["score"] < 1]
        for f in items[:3]:
            where = ".".join(x for x in (f["table"], f["column"]) if x)
            evidence = f". {f['examples']}" if f["examples"] else ""
            out.append(f"  - `{where}` {_cell(f['what'])} "
                       f"({', '.join(x for x in (share_text(f), f['basis']) if x)})"
                       f"{_cell(evidence)}")
        if len(items) > 3:
            out.append(f"  - and {len(items) - 3} more")
        if not items:
            out.append(f"  - {_cell(a['displayValue'])}")
    if errors := [a for a in audits if a["scoreDisplayMode"] == "error"]:
        out += ["", "## Errors", ""] + [f"- `{a['id']}`: {a['explanation']}" for a in errors]
    if b := report["budget"]:
        out += ["", f"## Budget {'passed' if b['passed'] else 'FAILED'}", ""]
        for r in b["assertions"]:
            mark = "✅" if r["passed"] else "⚠️" if r["level"] == "warn" else "❌"
            out.append(f"- {mark} `{r['assertion']}` expected {r['expected']}, got "
                       f"{_cell(str(r['actual']))}")
    if report["runWarnings"]:
        out += ["", "## Run warnings", ""] + [f"- {w}" for w in report["runWarnings"]]
    return "\n".join(out) + f"\n\n<sub>assay {report['assayVersion']}</sub>\n"
