"""Bidirectional LSTM with one layer, trained on the cleaned texts."""

from collections import Counter

import keras
import numpy as np
import tensorflow as tf
from keras import layers
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from common import check_upstream, path, write_json

PADDING, UNKNOWN = 0, 1


def build_vocabulary(texts, size) -> dict:
    counts = Counter(word for text in texts for word in text.split())
    # Sorted by frequency then by word, so that equal counts always give the same order.
    ordered = sorted(counts, key=lambda w: (-counts[w], w))[: size - 2]
    return {word: i + 2 for i, word in enumerate(ordered)}


def encode(texts, vocabulary, max_length) -> np.ndarray:
    encoded = np.full((len(texts), max_length), PADDING, dtype="int32")
    for i, text in enumerate(texts):
        ids = [vocabulary.get(w, UNKNOWN) for w in text.split()[:max_length]]
        encoded[i, max_length - len(ids):] = ids  # padding on the left: the LSTM ends on real words
    return encoded


def build_network(cfg, n_classes) -> keras.Model:
    use_max = {"max": True, "last": False}[cfg.pooling]
    network = [
        keras.Input((cfg.max_length,), dtype="int32"),
        layers.Embedding(cfg.vocabulary_size, cfg.embedding_dim),
        layers.SpatialDropout1D(cfg.spatial_dropout),
        layers.Bidirectional(layers.LSTM(cfg.units, return_sequences=use_max)),
        *([layers.GlobalMaxPooling1D()] if use_max else []),
        layers.Dropout(cfg.dropout),
        layers.Dense(64, activation="relu"),
        layers.Dropout(cfg.dropout),
        layers.Dense(n_classes, activation="softmax"),
    ]
    model = keras.Sequential(network)
    model.compile(keras.optimizers.Adam(cfg.learning_rate), "sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def train_lstm(cfg, train, test, out):
    """Same contract as models.train_classical."""
    check_upstream(cfg, path(cfg.data.processed_dir) / "config.json", ["seed", "preprocessing"])
    keras.utils.set_random_seed(cfg.seed)
    tf.config.experimental.enable_op_determinism()

    # Early stopping uses a part of the training set. The original script used the test set,
    # which makes its test accuracy optimistic.
    fit_part, val_part = train_test_split(train, test_size=cfg.model.validation_size,
                                          random_state=cfg.seed, stratify=train["label"])
    classes = list(cfg.data.labels)
    vocabulary = build_vocabulary(fit_part["text"], cfg.model.vocabulary_size)

    def inputs(frame):
        return encode(frame["text"].tolist(), vocabulary, cfg.model.max_length)

    def targets(frame):
        return frame["label"].map(classes.index).to_numpy()

    model = build_network(cfg.model, len(classes))
    stop = keras.callbacks.EarlyStopping("val_loss", patience=cfg.model.patience,
                                         restore_best_weights=True)
    fitted = model.fit(inputs(fit_part), targets(fit_part),
                       validation_data=(inputs(val_part), targets(val_part)),
                       epochs=cfg.model.epochs, batch_size=cfg.model.batch_size,
                       callbacks=[stop], verbose=2)

    predicted = model.predict(inputs(val_part), verbose=0).argmax(axis=1)
    validation = {
        "val_accuracy": round(float(accuracy_score(targets(val_part), predicted)), 6),
        "val_macro_f1": round(float(f1_score(targets(val_part), predicted, average="macro")), 6),
    }
    model.save(out / "model.keras")
    write_json(out / "vocabulary.json", vocabulary)
    history = [{k: float(v[i]) for k, v in fitted.history.items()} for i in fitted.epoch]
    return validation, model.predict(inputs(test), verbose=0), classes, history
