from __future__ import annotations

import importlib.util
import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from assay import config, runner
from assay.audits import REGISTRY, from_findings
from assay.categories import CATEGORIES
from assay.cli import main
from assay.gatherers.base import HEURISTIC, MEASURED, Finding, Findings
from assay.gatherers.tables import words
from assay.measures.columns import _one_edit, far_out, name_range
from assay.report import html, markdown

_spec = importlib.util.spec_from_file_location(
    "make_examples", Path(__file__).parents[1] / "examples" / "make_examples.py")
assert _spec and _spec.loader
make = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make)

TODAY = date.today()


def audit(target: Path, toml: str | None = None, **changes) -> dict:
    cfg = None
    if toml is not None:
        cfg = target.parent / f"{target.stem}-test.toml"
        cfg.write_text(toml)
    s = config.load(target, cfg)
    for k, v in changes.items():
        setattr(s, k, v)
    return runner.run(s)


def table(tmp_path: Path, frame: pd.DataFrame | dict, toml: str | None = None, name="t.csv",
          **changes) -> dict:
    pd.DataFrame(frame).to_csv(tmp_path / name, index=False)
    return audit(tmp_path / name, toml, **changes)


def found(report: dict, audit_id: str) -> list[dict]:
    a = report["audits"][audit_id]
    assert a["scoreDisplayMode"] != "error", a["explanation"]
    return [f for f in a["findings"] if f["score"] < 1]


@pytest.fixture(scope="module")
def shops(tmp_path_factory) -> dict[str, dict]:
    root = tmp_path_factory.mktemp("shops")
    make.clean(root / "clean", TODAY)
    make.messy(root / "messy", TODAY)
    (root / "none.toml").write_text("")
    out = {k: audit(root / k) for k in ("clean", "messy")}
    out |= {f"{k}-bare": runner.run(config.load(root / k, root / "none.toml"))
            for k in ("clean", "messy")}
    return out


# ---------------------------------------------------------------- planted problems


@pytest.mark.parametrize("audit_id", make.PLANTED)
def test_every_planted_problem_is_caught_where_it_was_planted(shops, audit_id):
    where = {(f["table"], f["column"]) for f in found(shops["messy"], audit_id)}
    assert make.PLANTED[audit_id] in where
    assert all(f["examples"] or f["rows"] is None for f in found(shops["messy"], audit_id))


@pytest.mark.parametrize("audit_id", make.PLANTED_DOCS)
def test_missing_documentation_is_caught(shops, audit_id):
    assert shops["messy"]["audits"][audit_id]["score"] == 0


def test_every_scored_audit_has_a_planted_problem():
    assert set(REGISTRY) == {*make.PLANTED, *make.PLANTED_DOCS, "checked-against-reality"}


@pytest.mark.parametrize("which", ["clean", "clean-bare"])
def test_clean_data_has_no_findings(shops, which):
    bad = {k: a["displayValue"] or a["explanation"] for k, a in shops[which]["audits"].items()
           if a["scoreDisplayMode"] == "error" or (a["score"] is not None and a["score"] < 1)}
    assert not bad


@pytest.mark.parametrize("seed", range(1, 9))
def test_other_clean_draws_have_no_findings(tmp_path, seed):
    make.clean(tmp_path / "shop", TODAY, seed=seed)
    report = audit(tmp_path / "shop")
    assert not {k: a["displayValue"] for k, a in report["audits"].items()
                if a["score"] is not None and a["score"] < 1}


def test_a_guess_never_fails_a_dataset(shops):
    for report in shops.values():
        for a in report["audits"].values():
            for f in a["findings"]:
                assert f["score"] >= 0.5 or f["basis"] == MEASURED


def test_no_config_still_finds_most_of_it(shops):
    caught = {k for k in make.PLANTED if found(shops["messy-bare"], k)}
    needs_config = {"freshness", "label-conflicts", "label-copies", "class-balance",
                    "thin-groups"}
    assert set(make.PLANTED) - caught == needs_config


# ------------------------------------------------------------------------- scoring


def test_score_is_halfway_between_worst_and_average():
    s = config.Settings(Path("."))
    f = Findings(10, [Finding("t", "a", "x", 1.0)])
    assert from_findings("missing-values", f, s, "missing", "").score == pytest.approx(0.45)
    f.items[0].basis = HEURISTIC
    assert from_findings("missing-values", f, s, "missing", "").score == pytest.approx(0.725)


def test_share_within_tolerance_scores_full_marks(tmp_path):
    r = table(tmp_path, {"a": [None] * 4 + list(range(96)), "b": range(100)})
    assert r["audits"]["missing-values"]["score"] == 1
    assert r["audits"]["missing-values"]["displayValue"] == "within tolerance"


def test_every_audit_is_in_one_category():
    refs = [r["id"] for c in CATEGORIES for r in c["auditRefs"]]
    assert sorted(refs) == sorted(REGISTRY)


def test_accuracy_is_manual_until_someone_checks(shops, tmp_path):
    a = shops["clean"]["audits"]["checked-against-reality"]
    assert a["scoreDisplayMode"] == "manual" and shops["clean"]["categories"]["accuracy"][
        "score"] is None
    r = table(tmp_path, {"a": range(9)}, '[accuracy]\nchecked = 200\nwrong = 11\nevidence="x"')
    assert r["categories"]["accuracy"]["score"] == pytest.approx(0.5)


def test_one_broken_measurement_does_not_sink_the_run(tmp_path, monkeypatch):
    from assay.measures import MEASURES

    def broken(tables, s):
        raise RuntimeError("boom")
    monkeypatch.setitem(MEASURES, "outliers", broken)
    r = table(tmp_path, {"a": range(9)})
    assert r["audits"]["outliers"]["scoreDisplayMode"] == "error"
    assert "boom" in r["audits"]["outliers"]["explanation"]
    assert r["audits"]["missing-values"]["score"] == 1
    html.render(json.loads(json.dumps(r, default=str)))


# ----------------------------------------------------------------- single measurements


def test_long_unbroken_tails_are_not_outliers():
    rng = np.random.default_rng(0)
    assert far_out(rng.normal(0, 1, 200_000), 3) is None
    assert far_out(rng.lognormal(3, 1.2, 200_000), 3) is None
    limits = far_out(np.append(rng.normal(170, 9, 5000), [1720, 0.17]), 3)
    assert limits is not None and limits[1] == 1720


def test_pareto_tails_rarely_look_like_outliers():
    rng = np.random.default_rng(1)
    hits = sum(far_out(rng.pareto(2.5, 5000), 3) is not None for _ in range(200))
    assert hits / 200 < 0.12  # a guess, so some false alarms are the price


@pytest.mark.parametrize("name,limits", [
    ("age", (0, 120)), ("customerAge", (0, 120)), ("mileage", (0, np.inf)), ("page", None),
    ("months_active", None), ("pct_change", None), ("discount_pct", (0, 100)),
    ("long", (-180, 180)), ("net_price", None), ("stage", None)])
def test_ranges_come_from_whole_words(name, limits):
    got = name_range(name)
    assert (got[:2] if got else None) == limits


@pytest.mark.parametrize("a,b,same", [
    ("northeast", "northeats", True), ("california", "californa", True),
    ("group 1", "group 2", False), ("737 3a4", "737 3h4", False), ("house", "mouse", True),
    ("south", "north", False), ("spain", "spain", True)])
def test_one_edit(a, b, same):
    assert _one_edit(a, b) is same


def test_words():
    assert words("customerID") == words("customer_id") == words("Customer-Id") == [
        "customer", "id"]


@pytest.mark.parametrize("values,flagged", [
    ([-999] * 5 + list(range(200)), True), ([-1] * 5 + list(range(200)), True),
    ([-1, 0, 1] * 60, False), ([999] * 5 + list(range(900, 1100)), False),
    ([-1, -2, -3] * 5 + list(range(200)), False), ([99] * 9 + [1, 2, 3] * 60, True)])
def test_sentinels(tmp_path, values, flagged):
    r = table(tmp_path, {"reading": values, "n": range(len(values))})
    assert bool(found(r, "hidden-missing")) is flagged


def test_day_and_month_first_dates_in_one_column(tmp_path):
    r = table(tmp_path, {"d": ["25/12/2024", "12/25/2024", "01/02/2024"] * 5})
    assert any("day-first" in f["what"] for f in found(r, "mixed-types"))
    r = table(tmp_path, {"d": ["25/12/2024", "13/11/2024", "01/02/2024"] * 5})
    assert not found(r, "mixed-types") and r["tables"][0]["time"] == "d (guessed)"


def test_near_duplicates_ignore_chance(tmp_path):
    rng = np.random.default_rng(0)
    coarse = pd.DataFrame(rng.integers(0, 3, (3000, 6)), columns=list("abcdef"))
    r = table(tmp_path, coarse)
    assert not found(r, "near-duplicate-rows")  # coarse rows match by luck
    assert all(f["basis"] == HEURISTIC for f in found(r, "duplicate-rows"))
    fine = pd.DataFrame(rng.normal(size=(3000, 6)), columns=list("abcdef"))
    fine.loc[7] = fine.loc[3] + [0, 0, 1, 0, 0, 0]
    (f,) = table(tmp_path, fine)["audits"]["near-duplicate-rows"]["findings"]
    assert f["rows"] == 1 and "rows 4 and 8 differ only in c" in f["examples"]


def test_columns_that_move_together_do_not_fake_duplicates(tmp_path):
    """Aircraft of one model share a maker, seats and engines; that is not duplication."""
    rng = np.random.default_rng(0)
    model = rng.integers(0, 80, 3000)
    facts = {f"f{i}": rng.integers(0, 40, 80)[model] for i in range(5)}
    r = table(tmp_path, {"code": [f"N{i}" for i in range(3000)], "model": model, **facts,
                         "year": rng.integers(1990, 2014, 3000)})
    assert r["tables"][0]["key"] == "code (guessed)"
    assert not found(r, "near-duplicate-rows") and not found(r, "duplicate-rows")


def test_label_conflicts_say_the_best_possible_accuracy(tmp_path):
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(100, 3)), columns=list("abc"))
    d["y"] = ["p", "q"] * 50
    d = pd.concat([d, d.head(10).assign(y=["q", "p"] * 5)], ignore_index=True)
    (f,) = found(table(tmp_path, d, '[tables.t]\nlabel = "y"'), "label-conflicts")
    assert f["rows"] == 10 and "above 90.9%" in f["what"] and f["basis"] == MEASURED


def test_columns_that_add_up_to_the_label(tmp_path):
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"casual": rng.integers(0, 90, 500), "member": rng.integers(0, 300, 500),
                      "temp": rng.normal(size=500)})
    d["riders"] = d["casual"] + d["member"]
    toml = '[tables.t]\nlabel = "riders"'
    (f,) = found(table(tmp_path, d, toml), "label-copies")
    assert f["column"] == "casual + member" and f["basis"] == MEASURED
    d["riders"] += rng.normal(0, 5, 500)
    assert not found(table(tmp_path, d, toml), "label-copies")


def test_a_bare_heading_is_not_a_license(tmp_path):
    (tmp_path / "README.md").write_text("# Things\n\n## License\n")
    assert table(tmp_path, {"a": range(9)})["audits"]["doc-license"]["score"] == 0
    (tmp_path / "README.md").write_text("## License\n\nCC BY 4.0\n\n- a : year\n")
    r = table(tmp_path, {"a": range(9)})
    assert "CC BY 4.0" in r["audits"]["doc-license"]["displayValue"]
    assert r["audits"]["doc-dictionary"]["score"] == 1


def test_references_match_across_types(tmp_path):
    d = tmp_path / "db"
    d.mkdir()
    pd.DataFrame({"customer_id": [1, 2, 3], "v": [1, 2, 3]}).to_csv(d / "customers.csv")
    pd.DataFrame({"customer_id": ["1", "2", "9", None]}).to_parquet(d / "orders.parquet")
    r = audit(d)
    (f,) = found(r, "references-resolve")
    assert f["rows"] == 1 and f["share"] == pytest.approx(1 / 3) and f["basis"] == HEURISTIC


def test_train_and_test_files_are_read_as_a_split(tmp_path):
    d = tmp_path / "kaggle"
    d.mkdir()
    rng = np.random.default_rng(0)
    full = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    full["user_id"] = np.arange(200) // 4
    full[:150].to_csv(d / "train.csv", index=False)
    pd.concat([full[150:], full[:5]]).to_csv(d / "test.csv", index=False)
    r = audit(d)
    assert found(r, "split-row-overlap")[0]["rows"] == 5
    assert found(r, "split-entity-overlap")[0]["column"] == "user_id"


def test_parquet_and_csv_agree(tmp_path):
    make.messy(tmp_path / "a", TODAY)
    (tmp_path / "b").mkdir()
    frame = pd.read_csv(tmp_path / "a" / "customers.csv")
    frame.to_parquet(tmp_path / "b" / "customers.parquet")
    one = audit(tmp_path / "a" / "customers.csv")
    two = audit(tmp_path / "b" / "customers.parquet")
    same = [k for k in REGISTRY if not k.startswith("doc-")]
    assert {k: one["audits"][k]["score"] for k in same} == \
        {k: two["audits"][k]["score"] for k in same}


def test_text_is_found_whatever_dtype_pandas_gives_it(tmp_path):
    """pandas 3 has a str dtype, pandas 2 object; categories and Arrow strings also exist."""
    values = ["East", "east ", "West", "West"] * 10
    for i, s in enumerate([pd.Series(values), pd.Series(values, dtype="object"),
                           pd.Series(values, dtype="category"),
                           pd.Series(values, dtype="string")]):
        path = tmp_path / f"t{i}.parquet"
        pd.DataFrame({"side": s, "n": range(40)}).to_parquet(path)
        assert found(audit(path), "category-variants"), s.dtype


@pytest.mark.parametrize("text", [
    "a\n", "a,b\n", "a,b\n1,2\n", "a,b\n,\n,\n", "a\nx\nx\nx\n", "a,b\ninf,1\n-inf,2\n3,3\n"])
def test_tiny_files_do_not_crash(tmp_path, text):
    p = tmp_path / "tiny.csv"
    p.write_text(text)
    r = audit(p, '[tables.tiny]\nlabel = "a"')
    assert not [a["explanation"] for a in r["audits"].values()
                if a["scoreDisplayMode"] == "error"]
    plain = json.loads(json.dumps(r, default=str))
    assert html.render(plain) and markdown.render(plain)


def test_nested_parquet_columns_are_read(tmp_path):
    p = tmp_path / "n.parquet"
    pd.DataFrame({"tags": [["a"], ["b", "c"], None], "o": [{"k": 1}] * 3}).to_parquet(p)
    assert not [a for a in audit(p)["audits"].values() if a["scoreDisplayMode"] == "error"]


def test_semicolons_latin1_and_bad_headers(tmp_path):
    p = tmp_path / "euro.csv"
    p.write_bytes("stadt;;stadt\nKöln;1;2\nBonn;3;4\n".encode("latin-1"))
    r = audit(p)
    assert r["tables"][0]["columns"] == 3 and "Latin-1" in r["runWarnings"][0]
    assert {f["what"] for f in found(r, "readable-file")} == {
        "column header: no name", "column header: name used more than once"}


def test_freshness_uses_the_clock_it_is_given(tmp_path):
    frame = {"day": pd.date_range("2024-01-01", periods=50).strftime("%Y-%m-%d")}
    toml = '[tables.t]\ntime_column = "day"\nmax_age_days = 10'
    fresh = table(tmp_path, frame, toml, now=datetime(2024, 2, 25))
    assert fresh["audits"]["freshness"]["score"] == 1
    assert table(tmp_path, frame, toml, now=datetime(2024, 4, 1))["audits"]["freshness"][
        "score"] == 0


# ------------------------------------------------------------------ privacy of the report


def test_personal_values_never_reach_a_report(tmp_path):
    make.messy(tmp_path / "shop", TODAY)
    f = tmp_path / "shop" / "customers.csv"
    d = pd.read_csv(f)
    d.loc[5:9, "email"] = "person1@example.com"
    d["phone"] = "?"
    d.to_csv(f, index=False)
    main(["audit", str(tmp_path / "shop"), "-q"])
    for p in (tmp_path / "shop" / ".assay").iterdir():
        assert "@example.com" not in p.read_text()


def test_no_examples_keeps_values_out(tmp_path):
    make.messy(tmp_path / "shop", TODAY)
    main(["audit", str(tmp_path / "shop"), "-q", "--no-examples"])
    for p in (tmp_path / "shop" / ".assay").iterdir():
        text = p.read_text()
        assert not [v for v in ("Northeats", "Guam", "'two'", "4836") if v in text]
    r = json.loads((tmp_path / "shop" / ".assay" / "report.json").read_text())
    assert "-999" not in json.dumps([a["findings"] for a in r["audits"].values()])


# ------------------------------------------------------------- config, budgets, exit status


def test_documentation_from_croissant_and_datapackage(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("a,b\n1,2\n")
    (tmp_path / "croissant.json").write_text(json.dumps({
        "conformsTo": "http://mlcommons.org/croissant/1.0", "license": "CC0-1.0",
        "creator": {"name": "Lab"}, "description": "Two numbers", "version": "2.0",
        "recordSet": [{"field": [{"name": "a", "description": "first"}]}]}))
    r = audit(p)
    assert r["audits"]["doc-owner"]["score"] == 1 and r["audits"]["doc-owner"]["basis"] == MEASURED
    assert r["audits"]["doc-dictionary"]["score"] == 0.5


def test_accepting_a_finding_records_the_reason(tmp_path):
    data = {"age": [200] * 3 + [30] * 60, "n": range(63)}
    assert found(table(tmp_path, data), "impossible-values")
    r = table(tmp_path, data, '[[accept]]\naudit = "impossible-values"\ncolumn = "age"\n'
                              'reason = "tree rings"')
    a = r["audits"]["impossible-values"]
    assert a["score"] == 1 and a["accepted"][0]["reason"] == "tree rings"


def test_exit_status(tmp_path, capsys):
    make.clean(tmp_path / "clean", TODAY)
    make.messy(tmp_path / "messy", TODAY)
    assert main(["audit", str(tmp_path / "clean"), "-q"]) == 0
    assert main(["audit", str(tmp_path / "messy"), "-q"]) == 1
    assert main(["audit", str(tmp_path / "nowhere"), "-q"]) == 2
    csv = str(tmp_path / "messy" / "customers.csv")
    assert main(["audit", csv, "-q"]) == 0  # no budget, so findings alone do not fail it
    assert main(["audit", csv, "-q", "--label", "nope"]) == 2
    assert "no column nope" in capsys.readouterr().err


@pytest.mark.parametrize("toml", [
    "[nope]", "[tables.t]\nlable = 'a'", "[tables.t]\nkey = 'a'", "[tables.other]\nlabel = 'a'",
    "[budget]\naudits = { outliers = 'maybe' }", "[budget]\ntolerances = { nope = 1 }",
    "[budget]\ntolerances = { missing = [0.5, 0.1] }", "[split]\ntrain = 't'"])
def test_config_mistakes_are_refused(tmp_path, toml):
    with pytest.raises(ValueError):
        table(tmp_path, {"a": [1, 2]}, toml)


def test_budget_does_not_pass_what_it_could_not_check(tmp_path):
    r = table(tmp_path, {"a": range(9)}, "[budget]\nmin = { accuracy = 0.1 }\n"
                                         "audits = { 'label-conflicts' = 'error' }")
    assert r["budget"]["failed"] == 2


def test_html_escapes_data(tmp_path):
    r = table(tmp_path, {"<script>x": ["</script><b>", "</SCRIPT><b>"] * 30, "n": range(60)})
    page = html.render(json.loads(json.dumps(r, default=str)))
    assert "<script>x" not in page.split('id="assay-report"')[0] and "</script><b>" not in page
