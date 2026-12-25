"""MLflow tracking: server or local fallback, and tags that link a run to Git and DVC."""

import hashlib
import os
import subprocess
import urllib.request
from contextlib import contextmanager

import yaml
from omegaconf import OmegaConf

from common import ROOT, path


def server_answers(uri: str, timeout: float) -> bool:
    try:
        with urllib.request.urlopen(f"{uri.rstrip('/')}/health", timeout=timeout) as response:
            return response.status == 200 and response.read().strip() == b"OK"
    except (OSError, ValueError):
        return False


def choose_uri(cfg) -> tuple[str, bool]:
    """Return (tracking URI, is it the fallback?)."""
    if not cfg.uri.startswith("http"):
        return cfg.uri, False
    if server_answers(cfg.uri, cfg.timeout_seconds):
        return cfg.uri, False
    print(f"MLflow server {cfg.uri} not reachable, using {cfg.fallback_uri}")
    return cfg.fallback_uri, True


def git(*args) -> str:
    try:
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
        return done.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"  # for example in an archive without the .git folder


def pointer_md5(pointer) -> str:
    """Hash of the raw data, as DVC wrote it in the .dvc file."""
    return yaml.safe_load(path(pointer).read_text(encoding="utf-8"))["outs"][0]["md5"]


def file_md5(file) -> str:
    return hashlib.md5(path(file).read_bytes()).hexdigest()


def lineage_tags(cfg) -> dict:
    changes = git("status", "--porcelain", "--", "src", "conf", "dvc.yaml", "data")
    return {
        "git.commit": git("rev-parse", "HEAD"),
        # true: code, configuration or data differ from the commit. The logged configuration then says which values were used.
        "git.dirty": str(changes != "").lower(),
        "data.raw.md5": pointer_md5(cfg.data.raw_pointer),
        # This hash is also in dvc.lock, as an output of the stage `prepare`.
        "data.train.md5": file_md5(f"{cfg.data.processed_dir}/train.csv"),
    }


def flatten(config, prefix="") -> dict:
    flat = {}
    for key, value in config.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


@contextmanager
def mlflow_run(cfg, name):
    """Yield the mlflow module inside an open run, or None when tracking is disabled."""
    if not cfg.tracking.enabled:
        yield None
        return
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    import mlflow

    uri, fallback = choose_uri(cfg.tracking)
    if fallback:
        path(cfg.tracking.fallback_artifacts).mkdir(parents=True, exist_ok=True)
        uri = uri.replace("sqlite:///", f"sqlite:///{ROOT.as_posix()}/")
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(cfg.tracking.experiment) is None:
        location = path(cfg.tracking.fallback_artifacts).as_uri() if fallback else None
        mlflow.create_experiment(cfg.tracking.experiment, artifact_location=location)
    mlflow.set_experiment(cfg.tracking.experiment)

    with mlflow.start_run(run_name=name):
        config = OmegaConf.to_container(cfg, resolve=True)
        logged = {k: config[k] for k in ("seed", "cv_folds", "preprocessing", "features", "model")}
        mlflow.log_params(flatten(logged))
        mlflow.set_tags(lineage_tags(cfg))
        yield mlflow
