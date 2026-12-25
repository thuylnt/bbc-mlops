"""Build the second version of the raw data: the first one without duplicated articles.

Run it once on data-v1, then `dvc add data/raw/bbc-text.csv`. 
Two articles are duplicates when they contain the same words in the same order, whatever the punctuation, spaces and case.
The first copy is kept.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import hydra

from common import HYDRA, path, read_csv, write_csv


def remove_duplicates(frame, text_column):
    key = frame[text_column].str.lower().str.findall(r"\w+").str.join(" ")
    return frame[~key.duplicated()].reset_index(drop=True)


@hydra.main(**{**HYDRA, "config_path": "../conf"})
def main(cfg) -> None:
    file = path(cfg.data.raw_path)
    before = read_csv(file)
    after = remove_duplicates(before, cfg.data.text_column)
    write_csv(file, after)
    print(f"{len(before)} rows -> {len(after)} rows")


if __name__ == "__main__":
    main()
