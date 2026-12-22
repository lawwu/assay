# assay

A [Lighthouse](https://github.com/GoogleChrome/lighthouse)-style auditor for datasets. Point it at
a CSV, a Parquet file or a folder of tables and it writes an HTML, JSON and Markdown report, with
an exit status for CI. It needs no model and no setup.

An assay tests a metal for purity. This does the same for data.

```bash
uv sync
uv run assay audit data.csv                          # writes .assay/ beside the data
uv run assay audit data.csv --label churned --split fold --entity customer_id
uv run assay audit warehouse/                        # a folder of tables, checked together
uv run assay audit warehouse/ --budget budget.toml   # exits 1 if the budget fails
uv run assay checks                                  # list every check
uv run assay init warehouse/                         # starter assay.toml
```

`--no-examples` keeps data values out of the report. Columns that look like personal data are
always hidden.

## How it scores

**The backbone is the six data quality dimensions defined by DAMA UK**, as published in the [UK
Government Data Quality
Framework](https://www.gov.uk/government/publications/the-government-data-quality-framework/the-government-data-quality-framework)
(2020, Open Government Licence). They are free to read, widely used and about records rather than
models. assay adds two categories: **Fit for learning**, and **Documentation**, which follows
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
| *Fit for learning* | Would a model learn the right thing? | contradictory labels, columns that give the label away, rows or entities on both sides of a split, time order, small classes, thin groups, redundant and constant columns |
| *Documentation* | Can someone new use it properly? | description, owner, license, source, version, data dictionary, personal data columns |

What is published and what is not: the six dimensions are DAMA UK's. **The checks, thresholds and
weights are assay's own judgement.** The framework gives no way to add dimensions up, so assay
gives no overall score; it names the weakest category instead.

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
| [cleanlab](https://github.com/cleanlab/cleanlab) | Finds likely label errors, outliers and near duplicates | Mostly needs a model's predictions or embeddings. Much stronger than assay on wrong labels: use it next |
| [Deepchecks](https://github.com/deepchecks/deepchecks) | Checks for data and models | AGPL; suites and conditions rather than a rubric |
| [AIDRIN](https://github.com/idtlab/AIDRIN) | "AI data readiness" metrics, including privacy and FAIR | The closest in spirit. Reports metrics; its docs describe no overall score or quality gate |

assay reuses the *formats* rather than the packages: it reads Croissant, Frictionless
`datapackage.json`, UCI `.names` files and CSV data dictionaries. The design, and parts of the report and
budget code, come from `plumb`. Dependencies are numpy, pandas and pyarrow. For BigQuery metadata
use `sounding`; assay reads files.

ISO/IEC 5259-2:2024 (data quality measures for machine learning) would suit the second half of the
rubric. It is paywalled and I could not read its list of measures, so assay does not claim to
follow it.

## Tried on real data

Tuned on the first two, which were used to remove false alarms. Bike Sharing was run afterwards.

**[nycflights13](https://github.com/hadley/nycflights13)** (5 tables, 336,776 flights, about 3
seconds, no config). 11 findings outside documentation. The key facts were confirmed with plain
pandas.

- *Real errors, 5 findings:* a wind speed of 1,048 mph; two airports missing the minus sign on their
  longitude and one with latitude and longitude swapped; 15.0% of flights with a tail number that
  is not in `planes`; St. Augustine listed twice, and JFK listed again under its old name,
  Idlewild; `FALCON XP` and `FALCON-XP`.
- *True but harmless, 6 findings:* `year` is always 2013, `wind_gust` is mostly empty, and so on.
- *False alarms, inside those findings:* Eareckson, in the Aleutians, really is at 174° east. Some
  airfields really do share a location, such as Albuquerque and Kirtland Air Force Base.
- *Missed without config:* 2.3% of flights go to 4 airports not in `airports`. The columns are
  called `dest` and `faa`, so the link must be declared.

**[Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)** (red and white, `--label
quality`). 240 of 1,599 red rows (15.0%) and 937 of 4,898 white rows (19.1%) repeat an earlier row,
which matters for any random split. The dataset page does not mention it. Two classes in each file have
under 30 rows. The almost-repeated rows it lists (0.5% to 0.8%) may be real separate wines.

**[Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)** (hourly, `--label
cnt`). No false alarms, but the first run *missed* that `casual + registered` is exactly the label.
assay now checks for that. It still says nothing about humidity readings of 0.

What that run changed: aircraft of one model share a maker, seats and engines, so 86% of `planes`
was first called almost-repeated. The chance estimate now allows for columns that move together.

## Limits

- **It cannot see accuracy.** Data can pass everything and be wrong. Compare a random sample with
  the source and record it under `[accuracy]`.
- **Documentation checks look for words, not truth.** The Datasheets authors say writing one should
  not be automated, because the point is the thinking. assay only notices when nobody has.
- **Names drive the guesses.** Keys, references, ranges and personal data are matched on English
  column names. A column called `x7` gets no range check.
- **Label conflicts are not label errors.** Rows can match because a feature is missing. A label
  wrong in a consistent way is invisible here; use cleanlab.
- **The chance estimate looks at pairs of columns.** Where three or more columns move together, honest
  rows can still look like repeats.
- **Almost-repeated means one column differs**, or only case, spaces and the 5th digit do. A row with
  two edited fields is missed. There is no fuzzy text matching.
- **pandas reads `NA`, `None` and `null` in a CSV as missing**, so Namibia's country code counts as
  a missing value.
- **Time gaps are whole days.** Missing hours are not seen.
- **Tables must fit in memory.** Text, images and nested data are not examined.
- Row numbers count from 1 after the header, and after any lines that could not be read.

**Speed.** 1 million rows by 20 columns takes 10 to 13 seconds on a laptop (`examples/bench.py`).
Counts such as missing values, repeats, keys, ranges and references use every row. Samples are used for
correlations (100,000 rows, and the report says so), for guessing a column's type, for the sum-of-columns
label check and for the chance estimate (20,000 rows).

## Examples and development

```bash
uv run python examples/make_examples.py    # writes shop_clean and shop_messy
uv run assay audit examples/shop_clean     # no findings, budget passes
uv run assay audit examples/shop_messy     # every check fires, exit status 1
uv run pytest && uv run ruff check && uv run ty check
```

`shop_messy` has a problem planted for every check, listed in `PLANTED`; tests require each to be
found in the right column. `shop_clean` holds things that look wrong and are not (a long-tailed
amount, a sparse column, negative temperatures), and must have no findings in nine random draws, and
none in the first draw with the config removed. Both were made by the author of the checks, so the real datasets are
the better evidence.

`measures/` count and collect evidence, `audits.py` turns that into scores, `categories.py` holds
the weights, and `report/` renders. To add a check: a function in `measures/`, an entry in
`audits.py`, a line in `categories.py`, and a planted problem in `examples/make_examples.py` (a test
fails without one).
