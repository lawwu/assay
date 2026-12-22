"""assay command line.

    assay audit PATH [--label COL] [--time COL] [--split COL] [--key COL[,COL]] [--entity COL]
                     [--config assay.toml] [--budget budget.toml] [--out DIR]
                     [--format html,json,md] [--no-examples]
    assay checks     print every check and what it looks for
    assay init PATH  write a starter assay.toml

Exit status: 0 on success, 1 when a budget assertion at level "error" fails, 2 on a usage,
config or read error.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

from assay import __version__, config
from assay.audits import REGISTRY
from assay.categories import CATEGORIES
from assay.gatherers.tables import SUFFIXES
from assay.report import html, markdown

STARTER = """\
# assay.toml: tell assay what it can only guess. Every line is optional.

[dataset]
# owner = "Data platform team"
# license = "CC-BY-4.0"

# [tables.orders]                  # a file's name without its extension
# key = ["order_id"]
# time_column = "ordered_at"
# max_age_days = 30
# label = "returned"
# split = "fold"
# entity = ["customer_id"]
# ranges = { quantity = [1, 500] }

[budget]
# min = { uniqueness = 0.9, validity = 0.9 }
# audits = { "key-unique" = "error" }
"""


def _json_default(o):
    return o.item() if hasattr(o, "item") else str(o)


def _apply_flags(settings: config.Settings, args) -> None:
    """--label and the rest apply to every table that has the column."""
    flags = {"label": args.label, "time_column": args.time, "split": args.split,
             "key": args.key, "entity": args.entity}
    if not any(flags.values()):
        return
    if settings.target.is_dir():
        raise ValueError("--label, --time, --split, --key and --entity work on a single file; "
                         "for a folder, set them per table in assay.toml")
    cfg = settings.tables.setdefault(settings.target.stem, config.TableConfig())
    for name, value in flags.items():
        if value:
            many = name in ("key", "entity")
            setattr(cfg, name, [v.strip() for v in value.split(",")] if many else value)


def cmd_audit(args) -> int:
    from assay import runner

    target = Path(args.path)
    if not target.exists():
        print(f"assay: {target} does not exist", file=sys.stderr)
        return 2
    if target.is_file() and target.suffix.lower() not in SUFFIXES:
        print(f"assay: can't read {target.suffix or 'a file with no extension'}; use one of "
              f"{', '.join(sorted(SUFFIXES))}", file=sys.stderr)
        return 2
    log = (lambda m: None) if args.quiet else (lambda m: print(f"· {m}", file=sys.stderr))
    try:
        settings = config.load(target, args.config and Path(args.config),
                               args.budget and Path(args.budget))
        if args.no_examples:
            settings.examples = False
        _apply_flags(settings, args)
        report = runner.run(settings, log)
    except (ValueError, OSError, pd.errors.ParserError) as e:
        print(f"assay: {e}", file=sys.stderr)
        return 2

    out = Path(args.out) if args.out else settings.root / ".assay"
    out.mkdir(parents=True, exist_ok=True)
    wanted = {f.strip() for f in args.format.split(",")}
    stem = "report" if target.is_dir() else f"{target.stem}"
    text = json.dumps(report, indent=2, default=_json_default)
    plain = json.loads(text)
    for ext, render in [("json", lambda: text), ("md", lambda: markdown.render(plain)),
                        ("html", lambda: html.render(plain))]:
        if ext in wanted:
            (out / f"{stem}.{ext}").write_text(render(), encoding="utf-8")

    recheck = out / f"{stem}-recheck.csv"
    recheck.unlink(missing_ok=True)  # one from an earlier run would mislead
    if plain["recheck"]:
        with recheck.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(plain["recheck"][0]))
            w.writeheader()
            w.writerows(plain["recheck"])

    for c in report["categories"].values():
        print(f"  {c['title']:<18} {html.points(c['score']):>3}")
    m = report["summary"]
    print(f"{m['measured']} measured findings, {m['heuristic']} to review "
          f"({report['timing']['total']:.1f}s)")
    if report["fixFirst"]:
        print("fix first:")
        for i, x in enumerate(report["fixFirst"], 1):
            print(f"  {i}. {x['title']}: {x['found']}")
    for w in report["runWarnings"]:
        print(f"note: {w}")
    print(f"wrote {out / stem}.{{{','.join(sorted(wanted))}}}")
    if plain["recheck"]:
        print(f"wrote {recheck}: {len(plain['recheck'])} labels to recheck, most doubtful first")
    b = report["budget"]
    if b is None:
        return 0
    print(f"budget: {'passed' if b['passed'] else 'FAILED'} "
          f"({b['failed']} failed, {b['warned']} warned)")
    for r in b["assertions"]:
        if not r["passed"]:
            print(f"  {r['level']}: {r['assertion']} expected {r['expected']}, "
                  f"got {r['actual']}")
    return 0 if b["passed"] else 1


def cmd_checks(args) -> int:
    for c in CATEGORIES:
        print(f"\n{c['title']}: {c['description']}")
        for ref in c["auditRefs"]:
            a = REGISTRY[ref["id"]]
            print(f"  {a.id:<24} weight {ref['weight']}  {a.title}")
    return 0


def cmd_init(args) -> int:
    path = Path(args.path) / "assay.toml"
    if path.exists():
        print(f"assay: {path} already exists", file=sys.stderr)
        return 2
    path.write_text(STARTER)
    print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="assay", description="Audit a dataset, Lighthouse style.")
    ap.add_argument("--version", action="version", version=f"assay {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="audit a data file or a folder of them")
    a.add_argument("path")
    a.add_argument("--label", help="the column a model would predict")
    a.add_argument("--time", help="the column that dates each row")
    a.add_argument("--split", help="the column naming each row's train/test side")
    a.add_argument("--key", help="column(s) that identify a row, comma-separated")
    a.add_argument("--entity", help="column(s) that must not straddle the split")
    a.add_argument("--config", help="assay.toml (default: PATH/assay.toml for a folder)")
    a.add_argument("--budget", help="a budget file; replaces [budget] in assay.toml")
    a.add_argument("--out", help="output folder (default: .assay beside the data)")
    a.add_argument("--format", default="html,json,md")
    a.add_argument("--no-examples", action="store_true", help="keep data values out of the report")
    a.add_argument("-q", "--quiet", action="store_true")
    a.set_defaults(fn=cmd_audit)
    sub.add_parser("checks", help="list every check").set_defaults(fn=cmd_checks)
    i = sub.add_parser("init", help="write a starter assay.toml")
    i.add_argument("path", nargs="?", default=".")
    i.set_defaults(fn=cmd_init)
    args = ap.parse_args(argv)
    return args.fn(args)
