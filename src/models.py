"""Classical models, trained on the TF-IDF features."""

import joblib
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB

from common import check_upstream, path


def build_classifier(cfg, seed):
    if cfg.name == "logreg":
        return LogisticRegression(C=cfg.C, max_iter=cfg.max_iter, random_state=seed)
    if cfg.name == "naive_bayes":
        return MultinomialNB(alpha=cfg.alpha)
    raise ValueError(f"Unknown classical model: {cfg.name}")


def train_classical(cfg, train, test, out):
    """Fit the model, save it in `out`, return (validation metrics, test probabilities, classes, history)."""
    features = path(cfg.data.features_dir)
    check_upstream(cfg, features / "config.json", ["seed", "preprocessing", "features"])
    x_train, y_train = load_npz(features / "train.npz"), train["label"]

    # The choice of hyperparameters relies on these scores, never on the test set.
    folds = StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    predicted = cross_val_predict(build_classifier(cfg.model, cfg.seed), x_train, y_train, cv=folds)
    validation = {
        "val_accuracy": round(float(accuracy_score(y_train, predicted)), 6),
        "val_macro_f1": round(float(f1_score(y_train, predicted, average="macro")), 6),
    }

    model = build_classifier(cfg.model, cfg.seed).fit(x_train, y_train)
    joblib.dump(model, out / "model.joblib")
    probabilities = model.predict_proba(load_npz(features / "test.npz"))
    return validation, probabilities, list(model.classes_), []
