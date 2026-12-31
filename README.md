# assay

A [Lighthouse](https://github.com/GoogleChrome/lighthouse)-style auditor for datasets you mean to
train a model on. Point it at a CSV, a Parquet file or a folder of tables, name the label, and it
writes an HTML, JSON and Markdown report that starts with what to fix first, with an exit status
for CI. You need no model: where a question can only be answered by trying to learn from the data,
assay fits a small one itself.

An assay tests a metal for purity. This does the same for data.

```bash
uv tool install git+https://github.com/lawwu/assay   # or clone it, `uv sync`, and use `uv run assay`
assay audit data.csv --label churned           # writes .assay/ beside the data
assay audit data.csv --label churned --split fold --entity customer_id --time signed_up
assay audit warehouse/                        # a folder of tables, checked together
assay audit warehouse/ --budget budget.toml   # exits 1 if the budget fails
assay checks                                  # list every check
assay init warehouse/                         # starter assay.toml
```

`--no-examples` keeps data values out of the report. Columns that look like personal data are
always hidden.

## What it asks about training data

| Category | Question | Checks |
| --- | --- | --- |
| Labels | Can the answers be trusted? | missing labels, identical rows with different answers, labels that look wrong |
| Leakage | Would a good score be honest? | columns that copy the label or nearly settle it alone (or by being filled in), a file sorted by label, the same or almost the same row, or the same entity, on both sides of a split, held-out rows older than train |
| Coverage | Does training data look like what the model will meet? | columns and label spread differently in held-out rows, a model that can tell the two apart, values train never has, drift in the newest fifth, small classes, thin groups |
| Signal | Is there something to learn, and enough rows? | whether anything predicts the label, whether more rows would help, whether the held-out set is big enough to trust, groups the columns say little about, redundant and constant columns |

Without a label most of these cannot run, and the report says so.

**The probe.** Several checks rest on one small model: 200 extremely randomized trees, 5-fold
cross-validated on up to 20,000 rows. Identical rows, and rows of one declared entity, always share
a fold. Suspected leaks are left out of it, and named; accept a column under `one-column-answers`
to put it back. It is a measuring instrument, not a baseline to beat.

**How it judges labels.** With classes that overlap, a model's disagreement with the labels fades on
the rows it is surest of. With labels wrong at random it does not. assay compares the two surest
fifths of rows, estimates where the disagreement levels off, and reports only when that is
clearly above zero. The rows to recheck come from [confident
learning](https://arxiv.org/abs/1911.00068) (Northcutt et al., 2021), the method behind cleanlab,
cut to those given under 10% by the probe. Plain confident learning flagged about 15% of rows in
data with honest, overlapping classes. Measured on labels flipped on purpose
(`examples/label_noise.py`, 5 draws each):

| Data | False alarms at 0% wrong | Caught at 3% | Caught at 10% | Rows named that were wrong, at 10% |
| --- | --- | --- | --- | --- |
| Clear classes | 0 of 5 | 3 of 5 | 5 of 5 | 100% |
| Overlapping classes | 0 of 5 | 0 of 5 | 5 of 5 | 81% |
| Handwritten digits (real) | 0 of 5 | 1 of 5 | 4 of 5 | 100% |
| Rare event | 0 of 5 | 2 of 5 | 0 of 5 | 95% |
| No signal | 0 of 5 | 0 of 5 | 0 of 5 | 68% |

The full list goes to `*-recheck.csv` beside the report, most doubtful first.

So silence is not proof: few wrong labels in a small table go unseen. And an outcome that is
partly luck looks just like wrong labels, because in the data it is the same thing.

**How it judges one strong column.** A column that explains 90% of the label by itself is always
questioned. Below that, strength can't separate a leak from a good predictor, but mistakes can. An
honest predictor is sure at its extremes and wrong in the middle, where the classes meet. A copy of
the label with a few wrong entries is wrong equally often everywhere; assay looks for that in columns
that explain 65% or more. When the label is a number, a copy puts at least 80% of rows in almost the
label's own order and the rest far off, where an honest predictor is a little off nearly everywhere.
Measured on columns whose nature is known (`examples/noisy_leaks.py`, 100 draws each):

| Column | 400 rows | 1,500 rows | 6,000 rows |
| --- | --- | --- | --- |
| *Leaks:* a yes/no flag, 3% wrong | 100% flagged | 100% | 100% |
| the same, when only 10% are yes | 85% | 99% | 100% |
| days since an event, 3% wrong | 27% | 98% | 100% |
| a number copied, 5% wrong | 100% | 100% | 100% |
| the same, for a skewed number | 100% | 100% | 100% |
| *Honest:* five shapes of steep yes/no predictor | 0% | 1% at most | 0% |
| two overlapping groups | 1% | 0% | 0% |
| three well-separated groups | 7% | 1% | 15% (all by the 90% rule) |
| a closely related number (r = 0.93) | 0% | 0% | 0% |

Two kinds can't be told apart from data alone, so a finding here is always a question, never a
measured fact. An honest yes/no test that is right 95% of the time looks exactly like a leaked flag
and is flagged. A leak that is itself graded, such as an amount that only tends to be higher
afterwards, looks like an honest predictor, and is flagged only above 90%.

Leakage follows the parts of [Kapoor and Narayanan's
taxonomy](https://doi.org/10.1016/j.patter.2023.100804) (2023) that data can show: duplicates across
the split (their L1.4), features that are not legitimate (L2), time (L3.1), rows that are not independent
(L3.2) and an unrepresentative test set (L3.3). Steps fitted before the split (L1.2, L1.3) happen in
code, which [plumb](https://github.com/lawwu/plumb) reads.

## How it scores

**Beside those four, the backbone is the six data quality dimensions defined by DAMA UK**, as published in the [UK
Government Data Quality
Framework](https://www.gov.uk/government/publications/the-government-data-quality-framework/the-government-data-quality-framework)
(2020, Open Government Licence). They are free to read, widely used and about records rather than
models. assay also scores **Documentation**, which follows
[Datasheets for Datasets](https://arxiv.org/abs/1803.09010) (Gebru et al.) and the properties
[Croissant](https://docs.mlcommons.org/croissant/docs/croissant-spec.html) requires.

| Category | Question | Checks |
| --- | --- | --- |
| Completeness | Is what should be here, here? | missing values, stand-ins for missing (`?`, -999, 1970-01-01), days with no rows |
| Uniqueness | Is each thing recorded once? | keys, repeated rows, almost-repeated rows |
| Consistency | Do values agree? | references between tables, mixed types and date formats, categories spelled several ways |
| Timeliness | Is it recent enough? | freshness, dates in the future |
| Validity | Are values possible? | impossible values, lines and headers that do not read, values standing alone |
| Accuracy | Does it match reality? | **not scored** until a person checks a sample |
| Documentation | Can someone new use it properly? | description, owner, license, source, version, data dictionary, personal data columns |

What is published and what is not: the six dimensions are DAMA UK's. **The checks, thresholds and
weights are assay's own judgement.** The framework gives no way to add dimensions up, so assay
gives no overall score. It names the weakest category (documentation aside) and lists what to fix
first, with labels and leakage ahead of the rest.

**Measured or heuristic.** Every finding says which it is.

- *Measured* is a fact about the data: 240 rows repeat an earlier row.
- *Heuristic* means the count is a fact but calling it a problem is a guess: an `age` of 230, a
  column that looks like a key and repeats. A heuristic finding never scores below 50, so a guess
  can ask for a review but cannot fail a dataset. Declare the fact in `assay.toml` and it becomes
  measured.

**From finding to score.** Each check has a (good, bad) tolerance: a share at or below *good*
scores 1, at or above *bad* scores 0, with a straight line between. An audit scores halfway between
its worst column and its average column, so one ruined column in a wide table still shows. A
category is the weighted mean of its scored audits, as in Lighthouse.

## Telling it more

Everything in [assay.toml](src/assay/config.py) is optional. The most useful parts:

```toml
[tables.orders]                    # a file's name without its extension
key = ["order_id"]
time_column = "ordered_at"
max_age_days = 30                  # freshness is scored only when you say how old is too old
label = "returned"
split = "fold"                     # or a [split] section naming a train file and a test file
entity = ["customer_id"]           # must not sit on both sides of the split
ranges = { quantity = [1, 500] }

[[references]]
table = "orders"
columns = ["customer_id"]
to_table = "customers"
to_columns = ["customer_id"]

[[accept]]                         # you looked, and it is fine; the reason is kept in the report
audit = "outliers"
column = "amount"
reason = "bulk orders are real"

[budget]                           # the CI gate
min = { uniqueness = 0.9 }
audits = { "key-unique" = "error", "outliers" = "warn" }
tolerances = { missing = [0.05, 0.5] }
```

Without it, assay guesses keys, the time column, references and the split from names and values.
The report lists what it guessed under "What assay took this to be". Exit status: 0 for success, 1
for a failed budget, 2 for a usage, config or read error. A budget line that could not be checked
counts as failed.

## What already exists, and what assay reuses

Read in December 2026 from each project's own pages.

| Tool | What it does | Why it isn't this |
| --- | --- | --- |
| [Great Expectations](https://github.com/great-expectations/great_expectations), [Soda](https://github.com/sodadata/soda-core), [Pandera](https://github.com/unionai-oss/pandera) | Test data against rules you write | You must know the rules first. Use one in production once assay has shown you which rules matter |
| [Deequ](https://github.com/awslabs/deequ) | The same on Spark, and can suggest rules | Needs Spark; pass or fail per rule, no report card |
| [ydata-profiling](https://github.com/ydataai/ydata-profiling) (now fg-data-profiling) | Profiles every column, with alerts | Best for exploring. No score, no CI gate. assay draws no charts; use this for them |
| [cleanlab](https://github.com/cleanlab/cleanlab) | Finds likely label errors, outliers and near duplicates | Mostly needs a model's predictions or embeddings. With a good model of your own, it will find more wrong labels than assay's small probe: use it next |
| [Deepchecks](https://github.com/deepchecks/deepchecks) | Checks for data and models | AGPL; suites and conditions rather than a rubric |
| [AIDRIN](https://github.com/idtlab/AIDRIN) | "AI data readiness" metrics, including privacy and FAIR | The closest in spirit. Reports metrics; its docs describe no overall score or quality gate |

assay reuses the *formats* rather than the packages: it reads Croissant, Frictionless
`datapackage.json`, UCI `.names` files and CSV data dictionaries. The design, and parts of the report
and budget code, come from [plumb](https://github.com/lawwu/plumb), which audits the model and its
code. Dependencies are numpy, pandas, pyarrow and scikit-learn. For BigQuery metadata use
[sounding](https://github.com/lawwu/sounding); assay reads files.

ISO/IEC 5259-2:2024 (data quality measures for machine learning) would suit the second half of the
rubric. It is paywalled and I could not read its list of measures, so assay does not claim to
follow it.

## Tried on real data

All public, none of it personal, health or financial. The first three were used to remove false
alarms; Occupancy and Covertype to fix bugs.

| Data | What it found | False alarms and misses |
| --- | --- | --- |
| [Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection) (train and test files) | `Light` alone explains 90% of the label. CO2 runs far higher in test (median 639 against 454), and 5.8% of test rows are warmer than any training row | The first run read these files wrongly: R leaves the row names out of the header, and every column was shifted by one. Fixed, and the report now says so |
| [Covertype](https://archive.ics.uci.edu/dataset/31/covertype) (581,012 rows, its documented split) | The training part has balanced classes and the test part does not: class 2 is 14% of one and 49% of the other. A probe picks the test row 78% of the time | "The row's place explains 16% of the label" is true, but only matters if you split without shuffling |
| [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (`--label cnt`) | `casual + registered` is exactly the label; `registered` alone explains 95%. Without them the rest still explain 92%. With 10 wrong counts planted, it listed those 10 rows and no others | Says nothing about humidity readings of 0 |
| [nycflights13](https://github.com/hadley/nycflights13) flights (label: over 15 minutes late) | `arr_delay` is the label in disguise. The rest explain 63% | `dep_delay` (49%) is a leak if you predict before departure. assay lists it but cannot know |
| [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) (`--label quality`) | 15.0% of red rows and 19.1% of white rows repeat an earlier row; two classes in each have under 30 rows | White wine was first said to have 17% wrong labels. The scores are tasters' opinions and the probe is weak there, so it now stays silent. Red sits near that edge |

As a folder of five tables with no config, nycflights13 also showed a wind speed of 1,048 mph, two
airports missing the minus sign on their longitude and one with latitude and longitude swapped,
15.0% of flights with a tail number not in `planes`, and airports listed twice. All were confirmed with
plain pandas. It also called one real airport misplaced (Eareckson, at 174° east), and missed
flights to 4 airports not in `airports`, because the columns are called `dest` and `faa` and that link
must be declared.

## Limits

- **It cannot see accuracy.** Data can pass everything and be wrong. Compare a random sample with
  the source and record it under `[accuracy]`.
- **Documentation checks look for words, not truth.** The Datasheets authors say writing one should
  not be automated, because the point is the thinking. assay only notices when nobody has.
- **Names drive the guesses.** Keys, references, ranges and personal data are matched on English
  column names. A column called `x7` gets no range check.
- **Consistent label errors are invisible.** If one kind of row is always mislabeled, a model learns
  the mistake. Label conflicts and doubtful labels need a person to say which side is wrong.
- **A leak is a question of time.** assay can say a column nearly settles the label; only you know
  whether it is known when the prediction is made. Weaker leaks are listed in the notes, not flagged.
- **The probe reads numbers, dates and categories**, not free text, images or long lists of
  classes (over 50). It needs 200 labeled rows. If it finds no signal, a better model still might.
- **Rows close together in time are not independent.** Without a declared entity, the probe can look
  better on sensor logs than a real forecast would.
- **Shift is not always harm.** A split by time should show some. Seasons look like drift.
- **The chance estimate looks at pairs of columns.** Where three or more columns move together, honest
  rows can still look like repeats.
- **Almost-repeated means one column differs**, or only case, spaces and the 5th digit do. A row with
  two edited fields is missed. There is no fuzzy text matching.
- **pandas reads `NA`, `None` and `null` in a CSV as missing**, so Namibia's country code counts as
  a missing value.
- **Time gaps are whole days.** Missing hours are not seen.
- **Tables must fit in memory.** Text, images and nested data are not examined.
- Row numbers count from 1 after the header, and after any lines that could not be read.

**Speed.** 1 million rows by 20 columns takes about 20 seconds on a busy laptop
(`examples/bench.py`), and Covertype (581,012 by 56) about 30.
Counts such as missing values, repeats, keys, ranges and references use every row. Samples are used for
correlations (100,000 rows, and the report says so), for guessing a column's type, for the sum-of-columns
label check and for the chance estimate (20,000 rows).

## Examples and development

```bash
uv run python examples/make_examples.py    # writes the four example folders
uv run assay audit examples/factory_messy  # learning problems: wrong labels, leaks, shift
uv run assay audit examples/shop_messy     # record problems; the budget fails, exit status 1
uv run assay audit examples/shop_clean     # no findings, budget passes
uv run python examples/label_noise.py      # the label-error study above
uv run python examples/noisy_leaks.py      # the one-column leak study above
uv run pytest -n 4 && uv run ruff check && uv run ty check
```

`uvx prek install` turns on the commit hooks. The GitHub workflows are locked to exact commits: after
changing one, run [`gh actions-lock`](https://github.com/github/gh-actions-lock) and
`uvx zizmor .github/`.

Between them `shop_messy` and `factory_messy` have a problem planted for every check, listed in
`PLANTED` and `PLANTED_ML`; tests require each to be found in the right column. `shop_clean` and
`factory_clean` hold things that look wrong and are not (a long-tailed amount, a sparse column, overlapping
classes), and must have no findings in seven random draws each. All were made by the author of the
checks, so the real datasets are the better evidence.

`measures/` count and collect evidence (`probe.py` is the small model), `advice.py` says what to do, `audits.py` turns that into scores, `categories.py` holds
the weights, and `report/` renders. To add a check: a function in `measures/`, an entry in
`audits.py`, a line in `categories.py`, and a planted problem in `examples/make_examples.py` (a test
fails without one).
