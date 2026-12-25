"""Stage `evaluate`: compare the trained models on the test set."""

import hydra

from common import HYDRA, path, read_csv, read_json, write_csv, write_json
from evaluation import compute_metrics, plot_confusion, plot_wordclouds, save_figure


@hydra.main(**HYDRA)
def main(cfg) -> None:
    reports = path(cfg.evaluation.reports_dir)
    figures = reports / "figures"
    labels = list(cfg.data.labels)
    test = read_csv(path(cfg.data.processed_dir) / "test.csv")

    metrics, errors = {}, test[["row", "label"]].copy()
    for name in cfg.evaluation.models:
        folder = path(cfg.evaluation.models_dir) / name
        predictions = read_csv(folder / "predictions.csv")
        if not predictions["row"].equals(test["row"]):
            raise ValueError(f"The predictions of {name} do not match the current test set")
        metrics[name] = {
            **{k: v for k, v in read_json(folder / "metrics.json").items() if k.startswith("val_")},
            **compute_metrics(test["label"], predictions["predicted"]),
        }
        save_figure(plot_confusion(test["label"], predictions["predicted"], labels, name),
                    figures / f"confusion_{name}.png")
        errors[name] = predictions["predicted"]
        errors[f"{name}_confidence"] = predictions["confidence"]

    save_figure(plot_wordclouds(test["text"], test["label"], labels, "Test articles, by true class",
                                cfg.evaluation.wordcloud_max_words, cfg.seed),
                figures / "word_clouds.png")

    # Articles that at least one model gets wrong, for the error analysis.
    wrong = errors[list(cfg.evaluation.models)].ne(errors["label"], axis=0).sum(axis=1)
    errors.insert(2, "models_wrong", wrong)
    write_csv(reports / "errors.csv",
              errors[wrong > 0].sort_values(["models_wrong", "row"], ascending=[False, True]))
    write_json(reports / "metrics.json", metrics)
    for name, values in metrics.items():
        print(f"{name:12s}", values)


if __name__ == "__main__":
    main()
