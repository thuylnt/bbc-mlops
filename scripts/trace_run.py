"""Go from an MLflow run back to its code, configuration and data.

    python scripts/trace_run.py <run_id>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow
import yaml
from hydra import compose, initialize_config_dir

from common import ROOT
from tracking import choose_uri, git


def md5_at(commit, file, find):
    return find(yaml.safe_load(git("show", f"{commit}:{file}")))


def main(run_id) -> None:
    with initialize_config_dir(str(ROOT / "conf"), version_base="1.3"):
        cfg = compose("config")
    uri, fallback = choose_uri(cfg.tracking)
    mlflow.set_tracking_uri(uri.replace("sqlite:///", f"sqlite:///{ROOT.as_posix()}/")
                            if fallback else uri)
    run = mlflow.get_run(run_id)
    tags, commit = run.data.tags, run.data.tags["git.commit"]

    raw = md5_at(commit, cfg.data.raw_pointer, lambda f: f["outs"][0]["md5"])
    print(f"run        {run_id} ({tags['model']}, accuracy {run.data.metrics['accuracy']:.4f})")
    print(f"code       {git('log', '-1', '--format=%h %s', commit)}")
    print(f"           modified since that commit: {tags['git.dirty']}")
    print(f"raw data   {tags['data.raw.md5']}")
    print(f"           {cfg.data.raw_pointer} at that commit: "
          f"{'same hash' if raw == tags['data.raw.md5'] else f'DIFFERENT, {raw}'}")
    print("parameters " + ", ".join(f"{k.split('.')[1]}={v}" for k, v in
                                    sorted(run.data.params.items()) if k.startswith("model.")))
    # The run may have received values on the command line: give them all again.
    overrides = " ".join(f"{k}={v}" for k, v in sorted(run.data.params.items())
                         if k.startswith("model.") and k != "model.name")
    script = "scripts/train_bert.py" if tags["model"] == "bert" else "src/train.py"
    print(f"\nTo run it again:\n  git checkout {commit[:10]}\n  dvc pull")
    if tags["git.dirty"] == "true":
        print("  (first set the preprocessing and features values logged in MLflow, "
              "then `dvc repro features`)")
    print(f"  python {script} model={tags['model']} {overrides}")


if __name__ == "__main__":
    main(sys.argv[1])
