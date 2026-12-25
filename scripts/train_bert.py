"""Fine-tune BERT once, outside the DVC pipeline, and log the run to MLflow.

It needs a GPU and the environment of requirements-bert.txt. It reads the split made by the stage `prepare`, 
but takes the original texts: BERT has its own tokenizer and does not need the cleaning. 
The result is kept in reports/bert.json.

    python scripts/train_bert.py model=bert
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup

from common import HYDRA, path, read_csv, write_csv, write_json
from evaluation import compute_metrics, plot_confusion, save_figure
from tracking import mlflow_run


def predict(model, batches):
    model.eval()
    outputs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in batches:
            outputs.append(model(**batch).logits.float().softmax(-1).cpu().numpy())
    return np.concatenate(outputs)


@hydra.main(**HYDRA)
def main(cfg) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    labels, bert = list(cfg.data.labels), cfg.model
    raw = read_csv(path(cfg.data.raw_path))[cfg.data.text_column]
    processed = path(cfg.data.processed_dir)
    train, test = read_csv(processed / "train.csv"), read_csv(processed / "test.csv")
    fit_part, val_part = train_test_split(train, test_size=bert.validation_size,
                                          random_state=cfg.seed, stratify=train["label"])

    tokenizer = AutoTokenizer.from_pretrained(bert.pretrained, revision=bert.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        bert.pretrained, revision=bert.revision, num_labels=len(labels)).cuda()

    def batches(frame, order=None, with_labels=False):
        order = np.arange(len(frame)) if order is None else order
        texts = raw.loc[frame["row"]].to_numpy()
        targets = frame["label"].map(labels.index).to_numpy()
        for start in range(0, len(order), bert.batch_size):
            ids = order[start:start + bert.batch_size]
            batch = tokenizer(list(texts[ids]), truncation=True, max_length=bert.max_length,
                              padding=True, return_tensors="pt").to("cuda")
            if with_labels:
                batch["labels"] = torch.tensor(targets[ids]).cuda()
            yield batch

    steps = bert.epochs * int(np.ceil(len(fit_part) / bert.batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr=bert.learning_rate,
                                  weight_decay=bert.weight_decay)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

    with mlflow_run(cfg, "bert") as mlflow:
        start = time.perf_counter()
        for epoch in range(bert.epochs):
            model.train()
            losses = []
            order = np.random.permutation(len(fit_part))
            for batch in batches(fit_part, order, with_labels=True):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
                losses.append(loss.item())
            guess = predict(model, batches(val_part)).argmax(1)
            scores = compute_metrics(val_part["label"], [labels[i] for i in guess])
            print(f"epoch {epoch + 1}: loss {np.mean(losses):.4f}, validation {scores}", flush=True)
            if mlflow:
                mlflow.log_metrics({"epoch_loss": float(np.mean(losses)),
                                    "epoch_val_accuracy": scores["accuracy"]}, step=epoch)
        seconds = time.perf_counter() - start

        probabilities = predict(model, batches(test))
        predicted = [labels[i] for i in probabilities.argmax(1)]
        metrics = {f"val_{k}": v for k, v in scores.items()}
        metrics.update(compute_metrics(test["label"], predicted))
        out = Path(HydraConfig.get().runtime.output_dir)
        table = test[["row", "label"]].assign(predicted=predicted,
                                              confidence=probabilities.max(1).round(4))
        write_csv(out / "predictions.csv", table)
        save_figure(plot_confusion(test["label"], predicted, labels, "bert"),
                    out / "confusion_matrix.png")
        if mlflow:
            mlflow.set_tags({"model": "bert", "stage": "outside the pipeline"})
            mlflow.log_metrics({**metrics, "train_seconds": seconds})
            mlflow.log_artifact(str(out / "confusion_matrix.png"), "figures")
            mlflow.log_artifact(str(out / "predictions.csv"))
            mlflow.log_artifacts(str(out / ".hydra"), "hydra")
            metrics["mlflow_run_id"] = mlflow.active_run().info.run_id
    errors = table[table["label"] != table["predicted"]].to_dict("records")
    write_json(path(cfg.evaluation.reports_dir) / "bert.json", {**metrics, "errors": errors})
    print(f"bert {metrics}, {seconds:.0f} s")


if __name__ == "__main__":
    main()
