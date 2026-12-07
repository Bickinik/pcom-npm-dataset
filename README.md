# npm vulnerability prediction - training data and model

Builds the training dataset for predicting the number of new GitHub-reviewed security advisories
(GHSA) per severity in the 90 days after 1 July 2026, for npm packages.
The record schema is `schema/PCOM-01 Revised Schema [Public].xlsx` (course material, not in this
repo; 224 columns once M0..M11 are expanded). `schema/training_data.sql` is the `CREATE TABLE`
generated from it.

Standard library only for the collector. Tests use `unittest` (and `openpyxl` for the Excel check,
skipped if missing).

## Datasets

| Folder | What | Rows | Packages | Downloads |
|---|---|---|---|---|
| `data/` | HW3 submission, tag `initial-training-data` | 4,094 | 134 | NULL (built with `--skip-downloads`) |
| `data_full/` | Full run of 2026-11-11, rebuilt 2026-11-14 with GitHub columns | 115,472 | 7,084 | filled |

Each folder has `training_data.sqlite`, `training_data.csv`, `build_info.json` and `errors.tsv`
(packages that failed).

In `data_full/`, the GitHub issue / pull request columns are filled for 4,401 of the 7,084
packages (62%). They are NULL when the package names no GitHub repository, the repository is gone
or blocked, or it is too large to fetch (one case). The two `*_reopened` series are NULL for all.

## Run

```bash
# 1. advisories (bulk clone, no API limits)
git clone --depth 1 https://github.com/github/advisory-database ../advisory-database

# 2. tests (offline)
python3 -m unittest discover -s tests -t .

# 3. smoke test on a few packages -> check the output by hand first
python3 -m npmdata.build_dataset --advisory-db ../advisory-database --max-packages 20 --out data_smoke

# 4a. HW3 dataset -> data/
python3 -m npmdata.build_dataset --advisory-db ../advisory-database \
    --extra-packages extra_packages.txt --n-advisory 250 --n-extra 250 --seed 42 \
    --workers 4 --skip-downloads

# 4b. full run -> data_full/ (resumable: raw responses are cached in cache/)
python3 -m npmdata.build_dataset --advisory-db ../advisory-database \
    --extra-packages extra_packages_random.txt --seed 42 --workers 4 --out data_full

# 4c. GitHub issue / PR columns: fetch once per repository into cache/github/ (several hours;
#     set GITHUB_TOKEN for 5,000 requests per hour; stop and rerun at any time), then rebuild
python3 -m npmdata.fetch_github data_full/training_data.sqlite
python3 -m npmdata.build_dataset --advisory-db ../advisory-database \
    --extra-packages extra_packages_random.txt --seed 42 --workers 4 --out data_full --github
```

On Windows, `run_full.ps1` runs the steps of the full run. If packages end up in `errors.tsv`,
rerun the same command; delete nothing from `cache/`.

### Which packages

Packages that appear in at least one GHSA, plus packages from a list without regard to advisories
(one name per line, `#` for comments). Without the second group almost every target would be 0.
Only packages with a stable release in the 12-month window produce rows.

- **`data/` (HW3):** 250 advisory packages and 250 names from `extra_packages.txt` (taken from
  npm search results), both drawn at random with seed 42. 134 of the 500 produced rows.
- **`data_full/`:** all 3,723 advisory packages, plus `extra_packages_random.txt`: 30,000 names
  drawn uniformly (seed 42) from all 4,657,015 names in `all-the-package-names` 2.0.2619
  (2026-11-09), made with `python -m npmdata.sample_names <tarball> --n 30000 --seed 42`.
  1,707 of the advisory packages and 5,377 of the 29,975 random packages (18%) produced rows.
  Only 302 packages (4.3%) have an advisory in the target window.

The share of packages with advisories is higher than in all of npm, so base rates in these
datasets are not the base rates of npm.

## Model (prediction rounds)

`model/` turns the records of a package into predicted counts of new advisories per severity
and, from round 5 on, into the probability of no new advisory per severity.
It needs the packages in `requirements-model.txt`; the collector stays standard library only.

```bash
# fit and predict
python -m model.train --snapshot cache/clean_2026-04-01/training_data.sqlite 2026-04-01 \
    --downloads-from data_full/training_data.sqlite 2026-07-01 --future-weight 0 \
    --kind blend --rule-weight 0.5 --decay-tau 180 \
    --classifier-param num_leaves=4 --classifier-param min_child_samples=100 \
    --output prob_no_advisory --selection-kappa 3 --out model/round5_model.json
python -m model.predict records.csv --model model/round5_model.json --out predictions.csv

# backtest: 5 folds split by package
python -m model.backtest --test data_full/training_data.sqlite 2026-07-01

# optional: an earlier snapshot as extra training rows (registry cache is reused, no downloads);
# pass it to the backtest with --extra and to train with a second --snapshot
python -m npmdata.build_dataset --advisory-db ../advisory-database \
    --extra-packages extra_packages_random.txt --skip-downloads \
    --prediction-date 2026-04-01 --out cache/snap_2026-04-01
```

`model.predict` reads a CSV in the record schema and writes a CSV with the schema's target
columns (`target_ghsa_<severity>_count_90d`), one record per package in the input. A count
model writes the expected counts as floats (`unknown` is always 0 because it is not modelled);
the round 5 model writes the probabilities of no advisory (`unknown` always 1).

Round 5 model (`model/round5_model.json`, used by the service): counts from the round 4 parts,
turned into the probability of no new advisory in the 90 days, per severity. The counts are
0.5 x the same decay rate rule + 0.5 x the hurdle model, whose classifier is kept simple
(trees with 4 leaves, at least 100 packages per leaf), so it relies on broad patterns. With independent severities
and expected counts lam, P(no advisory of severity s) = e^(-lam_s). The packages to predict
are picked by hand and are likely to get an advisory, so a package whose chance of any advisory
is p is treated as one with chance kappa p / (kappa p + 1 - p), kappa = 3; given at least one
advisory, P(no s) = (e^(-lam_s) - e^(-L)) / (1 - e^(-L)), L = the summed counts. Example: counts
0 / 1 / 0.3 / 0.1 (low / moderate / high / critical) give 1 / 0.37 / 0.74 / 0.90 without and
1 / 0.24 / 0.69 / 0.89 with the selection step. Fitted with the command above.

Round 4 model (`model/round4_model.json`): the round 3 model with a
different rate rule. Instead of the mean of the 6-month and 12-month rates, the rule weights
the package's advisories of each of the last 12 months by e^(-age / 180 days), where a month's
age is the mean age of its days, and scales the result to 90 days. Recent advisories count more
than older ones: an advisory last month counts about 1.7 times as much as one 3 months earlier and
about 6 times as much as one in the oldest month. The severity split and the hurdle part are the same
as in round 3 (`--decay-tau 180`, otherwise the same training command).

Round 3 model (`model/round3_model.json`): 0.8 x a rate rule + 0.2 x a
hurdle model. The rule continues the package's own advisory rate (the mean of its last 6 and 12
months, scaled to 90 days) and splits it by the package's severity mix, shrunk towards the mix
of all packages. The hurdle model works like the one of round 2, with all packages weighted
equally. It is trained on a snapshot with prediction date 2026-04-01, so its targets end on
2026-06-30. The snapshot is built like the one above with `--prediction-date 2026-04-01
--skip-downloads --github`, but from the advisory database as of 2026-06-30 (commit `396e25a`)
and with `--out cache/clean_2026-04-01`; download columns come from `data_full`, shifted by
three months. Packages selected because of a later advisory are left out. The static columns
come from the highest version, or from the newest release if the records have no purl.

Round 2 model (`model/round2_hurdle_model.json`): a hurdle model on the same features. A
LightGBM classifier gives the chance of any new advisory in the 90 days, and
one LightGBM Poisson model per severity, fitted only on packages that had an advisory in the
window, gives the expected count if there is one. The prediction is chance x count. Packages
with an advisory in the window count 5 times when fitting the classifier. It was fitted with the
static columns of the most recently published record; tag `pcom-entry-2` has that code.

Round 1 model (`model/round1_model.json`): LightGBM with a Poisson loss, one model per severity,
on package-level features built from the schema columns only (`model/features.py`): release
activity, size and dependency counts, downloads, advisory history, and GitHub issue and pull
request activity. Columns that are empty in the records are treated as missing values.
`model/round1_model_no_github.json` is an earlier version without the GitHub columns.

## Prediction service (automated rounds)

From round 2 on, the competition software calls a service on a VM
(protocol: [pcom-course-setup](https://github.com/riehlegroup/pcom-course-setup)).
`model/service.py` wraps the predictor: `POST /predict` gets a download URL for the test records
and an upload URL for the prediction, `GET /health` answers `{"health":"up"}`. If a round fails
for any reason, the service uploads "no new advisories" (counts 0, or probabilities 1) instead
of nothing. After the upload it keeps the test records of the round in `rounds/` (not in git).

```bash
# on the VM, with Docker
docker build -t pcom-predict .
docker run -d --name pcom-predict --restart unless-stopped -p 8000:8000 pcom-predict

# or without Docker
pip install -r requirements-service.txt
uvicorn model.service:app --host 0.0.0.0 --port 8000

curl http://localhost:8000/health
docker logs pcom-predict        # predictions and the evaluation result of each round
```

## Layout

```
npmdata/schema.py        column list + DDL from the record schema
npmdata/advisories.py    advisory-database -> GHSA counts and targets
npmdata/registry.py      registry document -> version rows
npmdata/downloads.py     daily downloads -> monthly sums
npmdata/sources.py       HTTP + cache (network)
npmdata/github.py        issues and pull requests of a repository -> monthly columns
npmdata/fetch_github.py  fetch issues and pull requests for the packages of a dataset
npmdata/fetch_github_security.py  issues and pull requests with security words in the title
npmdata/build_dataset.py orchestration, SQLite + CSV output
npmdata/sample_names.py  random package names for the full run
model/features.py        records of one package -> feature vector
model/data.py            load snapshots, mark outcome-selected packages
model/models.py          baselines, Poisson regression, LightGBM, rate rule and blend
model/backtest.py        5-fold backtest split by package
model/train.py           fit the model -> JSON file
model/service.py         web service for the automated rounds (/health, /predict)
model/predict.py         records -> predicted counts or probabilities per package
tests/                   offline tests (fixture: real minimist registry document)
```
