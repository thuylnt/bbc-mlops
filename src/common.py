"""Small helpers shared by the stages of the pipeline."""

import json
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
HYDRA = {"version_base": "1.3", "config_path": "../conf", "config_name": "config"}


def path(relative) -> Path:
    """Absolute path of a file given relative to the repository root."""
    return ROOT / relative


def write_json(file, content) -> None:
    # newline="\n": the same content must give the same DVC hash on every system.
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8", newline="\n") as f:
        json.dump(content, f, indent=2, sort_keys=True)
        f.write("\n")


def read_json(file):
    return json.loads(Path(file).read_text(encoding="utf-8"))


def write_csv(file, frame: pd.DataFrame) -> None:
    Path(file).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(file, index=False, encoding="utf-8", lineterminator="\n")


def read_csv(file) -> pd.DataFrame:
    """Read a CSV without turning words such as "null" or "nan" into missing values."""
    return pd.read_csv(file, encoding="utf-8", keep_default_na=False, na_values=[""])


def upstream_config(cfg: DictConfig) -> dict:
    """Part of the configuration that is already frozen in the prepared data and features."""
    part = {"seed": cfg.seed, "preprocessing": cfg.preprocessing, "features": cfg.features}
    return OmegaConf.to_container(OmegaConf.create(part), resolve=True)


def check_upstream(cfg: DictConfig, file, keys) -> None:
    """Refuse to run when the files on disk were built with another configuration.

    `python src/train.py preprocessing.normalizer=stem` changes nothing in the files that were prepared earlier. 
    Without this check the run would be logged with a wrong parameter.
    """
    built_with, asked = read_json(file), upstream_config(cfg)
    different = [k for k in keys if built_with[k] != asked[k]]
    if different:
        raise ValueError(
            f"{file} was built with other values for {different}. These sections belong to earlier stages: "
            "change them in conf/ and run `dvc repro`, or use `dvc exp run -S conf/<file>.yaml:<key>=<value>`."
        )
