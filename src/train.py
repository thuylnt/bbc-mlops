"""Stage `train`: train one model, score it, and log the run to MLflow.

    python src/train.py model=logreg model.C=2
    python src/train.py --multirun model=naive_bayes model.alpha=0.01,0.1,1

Everything is written in the output folder of the Hydra run, next to `.hydra/config.yaml`.
The DVC pipeline calls the same script with `hydra.run.dir=models/<model>`.
"""

import time
from pathlib import Path

import hydra
import pandas as pd
from hydra.core.hydra_config import HydraConfig

from common import HYDRA, path, read_csv, write_csv, write_json
from evaluation import compute_metrics, plot_confusion, plot_wordclouds, save_figure
from tracking import mlflow_run


@hydra.main(**HYDRA)
def main(cfg) -> float:
    if cfg.model.name == "lstm":
        from model_lstm import train_lstm as train_model  # TensorFlow is imported only if needed
    else:
        from models import train_classical as train_model

    run_dir = Path(HydraConfig.get().runtime.output_dir)
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    processed = path(cfg.data.processed_dir)
    train, test = read_csv(processed / "train.csv"), read_csv(processed / "test.csv")
    labels = list(cfg.data.labels)

    with mlflow_run(cfg, cfg.model.name) as mlflow:
        start = time.perf_counter()
        validation, probabilities, classes, history = train_model(cfg, train, test, model_dir)
        seconds = time.perf_counter() - start

        predictions = pd.DataFrame(
            {
                "row": test["row"],
                "label": test["label"],
                "predicted": [classes[i] for i in probabilities.argmax(axis=1)],
                "confidence": probabilities.max(axis=1).round(4),
            }
        )
        metrics = {**validation, **compute_metrics(test["label"], predictions["predicted"])}
        write_csv(run_dir / "predictions.csv", predictions)
        write_json(run_dir / "metrics.json", metrics)

        if mlflow:
            mlflow.set_tags({"model": cfg.model.name, "stage": "train"})
            mlflow.log_metrics({**metrics, "train_seconds": seconds})
            for step, values in enumerate(history):
                mlflow.log_metrics({f"epoch_{k}": v for k, v in values.items()}, step=step)
            figures = run_dir / "figures"
            save_figure(plot_confusion(test["label"], predictions["predicted"], labels,
                                       cfg.model.name), figures / "confusion_matrix.png")
            save_figure(plot_wordclouds(test["text"], predictions["predicted"], labels,
                                        f"Words of the articles predicted by {cfg.model.name}",
                                        cfg.evaluation.wordcloud_max_words, cfg.seed),
                        figures / "word_clouds.png")
            mlflow.log_artifacts(str(figures), "figures")
            mlflow.log_artifacts(str(model_dir), "model")
            mlflow.log_artifacts(str(run_dir / ".hydra"), "hydra")
            mlflow.log_artifact(str(run_dir / "predictions.csv"))

    print(cfg.model.name, metrics)
    return metrics["val_macro_f1"]


if __name__ == "__main__":
    main()
