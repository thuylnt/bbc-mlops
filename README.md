# BBC news classification: an MLOps chain

Classify news articles into five topics (business, entertainment, politics, sport, tech).
The chain is built with Git, Hydra, DVC, MLflow and Pandera. The report explains the choices.

## Rebuild everything

You need Python 3.11 and Git. A GPU is not needed. Tested on Windows 11.

### 1. Clone the repository and install the environment

```bash
git clone <repository> bbc-mlops
cd bbc-mlops
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Windows, clone into a short path: TensorFlow contains long file names.

### 2. Start MLflow, or skip this step

The pipeline logs to <http://127.0.0.1:5000>. Start the server in one of the two ways below.
If an MLflow server already answers on port 5000 (for example the one of the course starter kit), skip this step: 
the runs go to the experiment `bbc-classification` of that server.

**Option 1: Docker (recommended).** Needs Docker with Compose.

```bash
make up              # or, without make: docker compose up -d --build
```

The server runs in the background. Its runs, models and artifacts are kept in the Docker volume
`mlflow-data`. `make logs` follows its logs and `make down` stops it. The runs stay in the volume.
If port 5000 is taken by another service, choose another port, for example
`MLFLOW_PORT=5001 make up`, and set `MLFLOW_TRACKING_URI=http://127.0.0.1:5001` in the terminal where you run the pipeline.

**Option 2: run the server directly**, in the Python environment.

```bash
mkdir mlflow_server
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow_server/mlflow.db --artifacts-destination mlflow_server/artifacts
```

Leave it running and use a second terminal (with the environment activated) for the next steps.

In both cases, open <http://127.0.0.1:5000>. For a server at another address, set `MLFLOW_TRACKING_URI`.

Without a server, the runs go to a local file. To read them afterwards:
`mlflow ui --backend-store-uri sqlite:///mlflow_local/mlflow.db`.

### 3. Restore the data

Unzip the DVC remote folder outside the repository, then give its path. The path stays in
`.dvc/config.local`, which is not in Git.

```bash
dvc remote add -d --local storage /path/to/bbc-mlops-dvc-remote
dvc pull
```

### 4. Rebuild the models

```bash
dvc repro            # everything is up to date after the pull, so nothing runs
dvc repro --force    # run every stage again, about 5 minutes on a CPU
dvc metrics show
```

The first run downloads the NLTK data (stop words, WordNet) once.
After `dvc repro --force`, the metrics of Logistic Regression and Naive Bayes are the same.
The LSTM is not fully reproducible: the first training in a Python process can give different
metrics, and a different processor can change the last decimals.

## Use it

```bash
python src/train.py model=logreg model.C=2                                # one run
python src/train.py --multirun model=naive_bayes model.alpha=0.001,0.01,0.1,1   # a sweep
dvc exp run -S conf/preprocessing/default.yaml:normalizer=stem            # change an earlier stage
dvc exp show --only-changed
python scripts/trace_run.py <mlflow run id>                               # from a run to its code and data
pytest
```

`src/train.py` only trains. Preprocessing and TF-IDF are earlier stages, so a change there must
go through DVC. The script refuses to run on features built with other parameters.
`dvc exp run -S` leaves the change in the workspace: before the next experiment, go back with
`git checkout -- conf dvc.lock reports` and `dvc checkout`.

## Organisation

| Path | Content |
| --- | --- |
| `conf/` | Hydra configuration: every parameter, one file per model |
| `src/` | One script per stage, and the shared modules |
| `scripts/` | Outside the pipeline: data v2, BERT, tracing of a run |
| `docker-compose.yml`, `docker/`, `Makefile` | MLflow server in Docker (`make help` lists the commands) |
| `dvc.yaml`, `dvc.lock` | The pipeline, and the hashes of its last execution |
| `data/raw/*.dvc` | Pointer to the raw data |
| `reports/` | Metrics, experiment tables and MLflow export in Git, figures in DVC |
| `tests/` | Tests of the configuration, the data rules, the cleaning and the tracking |
| `report/` | The report: `report.html`, its figures in `img/`, and `report.pdf` printed from it |

`reports/` also holds what the report quotes:

| File | Content |
| --- | --- |
| `dvc_experiments.csv` | The DVC experiments on the preprocessing (`dvc exp show --csv`) |
| `data_versions_diff.md` | `dvc metrics diff` between data-v1 and data-v2, same parameters |
| `mlflow_runs.csv` | Every MLflow run. The column `note` marks the runs that must not be used |
| `bert.json` | Result of BERT |

| Tag | State |
| --- | --- |
| `data-v1` | The dataset as provided, 2225 rows |
| `baseline` | The pipeline on data-v1, before the data cleaning (C=10, alpha=0.01, LSTM 128 units) |
| `data-v2` | 103 duplicated articles removed, 2122 rows |
| `final` | Best configuration, on data-v2 |

The tag `baseline` already uses the parameters chosen by the sweeps, so that the only change
between `baseline` and the commit `1e96c15` (same pipeline on data-v2) is the data:
`git diff baseline 1e96c15 -- conf src` is empty. `dvc metrics diff baseline 1e96c15` gives
`reports/data_versions_diff.md`.

Line endings are LF on every system (`.gitattributes`), because DVC hashes the bytes of the files.
The commits before `fix/line-endings` were made with CRLF files: on another system,
`dvc status` at those commits can show changes that are only line endings.

### How the data versions were made

- **data-v1** is the file provided with the project, tracked with `dvc add data/raw/bbc-text.csv`.
- **data-v2** was made once from data-v1 with `scripts/make_data_v2.py`: two articles are duplicates
  when they have the same words in the same order, and the first copy is kept.

For reference only, the commands were:

```bash
git checkout data-v1 && dvc checkout
python scripts/make_data_v2.py
dvc add data/raw/bbc-text.csv
git add data/raw/bbc-text.csv.dvc && git commit -m "data: remove duplicated articles (v2)"
dvc push
```

`dvc pull` restores both versions, so there is no need to run the script again.

## BERT

BERT is not a stage of the pipeline, because it needs a GPU and a second environment
(`requirements-bert.txt`). The script reads the split made by the stage `prepare`:

```bash
python -m venv .venv-bert
.venv-bert\Scripts\activate          # Linux: source .venv-bert/bin/activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-bert.txt
python scripts/train_bert.py model=bert
```

Its result is in `reports/bert.json` (test accuracy 98.9 %). The fine-tuned model (about 440 MB)
is not in the DVC remote.
