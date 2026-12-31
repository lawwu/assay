# assay

An auditor for datasets. The README's last section says what each folder does and how to add a check.

```bash
uv sync --locked
uv run pytest -k near_duplicates   # one area; tests that use the `shops` fixture take far longer
uv run pytest -n 4 && uv run ruff check && uv run ty check   # the whole suite takes minutes
```

- **Don't run `ruff format`.** The code is wrapped by hand, and formatting would rewrite most files.
- **A report must be repeatable.** Every random draw has a fixed seed. If a change alters a draw, a
  tree or a threshold, the tables of measured rates in the README no longer hold: rerun
  `examples/label_noise.py` and `examples/noisy_leaks.py` and update them.
- **The probe is an instrument.** Tuning it for a better score isn't an improvement; fewer false
  alarms on honest data is. `shop_clean` and `factory_clean` must stay free of findings.
- **Data values are private.** Put a value in a finding only through `show()`, which hides personal
  columns and obeys `--no-examples`.
- **Example data is generated.** Change `examples/make_examples.py`, not the files it writes,
  which include the READMEs and `assay.toml` in the example folders.
- **Workflows are locked.** After changing one, run `gh actions-lock` and commit `actions.lock`.
  Keep comments off `uses:` lines, since relocking drops them.
