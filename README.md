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
`mlflow-data`. `make logs` follows its logs and `make down` stops it; the runs stay in the volume.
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
