"""Stage `features`: TF-IDF matrices for the classical models."""

import hydra
import joblib
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from common import HYDRA, check_upstream, path, read_csv, upstream_config, write_json


def build_vectorizer(cfg) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=tuple(cfg.ngram_range),
        sublinear_tf=cfg.sublinear_tf,
        norm=cfg.norm,
        min_df=cfg.min_df,
        max_features=cfg.max_features,
    )


@hydra.main(**HYDRA)
def main(cfg) -> None:
    processed, out = path(cfg.data.processed_dir), path(cfg.data.features_dir)
    check_upstream(cfg, processed / "config.json", ["seed", "preprocessing"])
    train, test = read_csv(processed / "train.csv"), read_csv(processed / "test.csv")

    vectorizer = build_vectorizer(cfg.features)
    out.mkdir(parents=True, exist_ok=True)
    x_train = vectorizer.fit_transform(train["text"])  # fitted on the training set only
    save_npz(out / "train.npz", x_train)
    save_npz(out / "test.npz", vectorizer.transform(test["text"]))
    joblib.dump(vectorizer, out / "vectorizer.joblib")
    write_json(out / "config.json", upstream_config(cfg))
    print(f"TF-IDF matrix: {x_train.shape[0]} x {x_train.shape[1]}")


if __name__ == "__main__":
    main()
