"""Stage `prepare`: clean the texts and split them into a training and a test set."""

import hydra
import pandas as pd
from sklearn.model_selection import train_test_split

from common import HYDRA, path, read_csv, upstream_config, write_csv, write_json
from text_cleaning import build_cleaner


def prepare(raw: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = build_cleaner(cfg.preprocessing)
    frame = pd.DataFrame(
        {
            "row": raw.index,  # line in the raw file, to come back to the original article
            "label": raw[cfg.data.label_column],
            "text": raw[cfg.data.text_column].map(clean),
        }
    )
    # Not stratified, like the original scripts: on data-v1 the test set is the reference one.
    return train_test_split(frame, test_size=cfg.preprocessing.test_size, random_state=cfg.seed)


@hydra.main(**HYDRA)
def main(cfg) -> None:
    train, test = prepare(read_csv(path(cfg.data.raw_path)), cfg)
    out = path(cfg.data.processed_dir)
    write_csv(out / "train.csv", train)
    write_csv(out / "test.csv", test)
    config = upstream_config(cfg)
    config.pop("features")
    write_json(out / "config.json", config)
    print(f"{len(train)} training and {len(test)} test articles")


if __name__ == "__main__":
    main()
