"""Rebuild the notebook SVM and a small Transformer on a shared, stratified split."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

LABELS = ["Negative", "Neutral", "Positive"]
SEED = 42
LENGTH = 96
VOCAB_SIZE = 5000


def split_reviews(df, limit):
    df = df.dropna(subset=["CleanText", "Sentiment"])
    df = df[df.CleanText.str.strip().ne("")]
    if set(df.Sentiment) != set(LABELS):
        raise ValueError("Expected Negative, Neutral and Positive labels")
    if limit and limit < len(df):
        df, _ = train_test_split(
            df, train_size=limit, stratify=df.Sentiment, random_state=SEED
        )
    df = df.reset_index(drop=True)
    train, test = train_test_split(
        df, test_size=0.2, stratify=df.Sentiment, random_state=SEED
    )
    if any(set(rows.Sentiment) != set(LABELS) for rows in (train, test)):
        raise ValueError("Use more examples so each split contains all three labels")
    return train, test


def vocabulary(texts):
    words = Counter(token for text in texts for token in text.split())
    # Reserve zero for padding and one for unknown words.
    return {word: i for i, (word, _) in enumerate(words.most_common(VOCAB_SIZE - 2), 2)}


def encode(texts, vocab):
    encoded = np.zeros((len(texts), LENGTH), dtype=np.int32)
    for i, text in enumerate(texts):
        tokens = text.split()[:LENGTH]
        encoded[i, : len(tokens)] = [vocab.get(word, 1) for word in tokens]
    return encoded


def build_model(vocab_size):
    os.environ.setdefault("KERAS_BACKEND", "jax")
    import keras
    from keras import layers, ops

    keras.utils.set_random_seed(SEED)
    tokens = keras.Input(shape=(LENGTH,), dtype="int32")
    valid = ops.not_equal(tokens, 0)
    # Use positions with a batch dimension so the embedding table is trainable.
    positions = ops.cumsum(ops.ones_like(tokens), axis=1) - 1
    x = layers.Embedding(vocab_size, 48)(tokens) + layers.Embedding(LENGTH, 48)(
        positions
    )
    attention = layers.MultiHeadAttention(num_heads=3, key_dim=16, dropout=0.1)(
        x, x, attention_mask=ops.expand_dims(valid, axis=1)
    )
    x = layers.LayerNormalization()(x + attention)
    hidden = layers.Dense(96, activation="gelu")(x)
    x = layers.LayerNormalization()(x + layers.Dense(48)(hidden))
    pooled = layers.GlobalAveragePooling1D()(x, mask=valid)
    output = layers.Dense(len(LABELS), activation="softmax")(
        layers.Dropout(0.2)(pooled)
    )
    model = keras.Model(tokens, output)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy"
    )
    return model


def metrics(truth, predicted):
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "recall_by_class": dict(
            zip(
                LABELS,
                recall_score(
                    truth, predicted, labels=LABELS, average=None, zero_division=0
                ).tolist(),
            )
        ),
    }


def compare(df, limit=60000, epochs=4):
    train, test = split_reviews(df, limit)
    svm = make_pipeline(
        TfidfVectorizer(
            max_features=5000, ngram_range=(1, 2), min_df=3, sublinear_tf=True
        ),
        LinearSVC(class_weight="balanced", random_state=SEED),
    )
    svm.fit(train.CleanText, train.Sentiment)
    vocab = vocabulary(train.CleanText)
    y = np.array([LABELS.index(label) for label in train.Sentiment], dtype=np.int32)
    weights = len(y) / (len(LABELS) * np.bincount(y))
    model = build_model(len(vocab) + 2)
    model.fit(
        encode(train.CleanText, vocab),
        y,
        sample_weight=weights[y].astype("float32"),
        epochs=epochs,
        batch_size=64,
        verbose=2,
    )
    scores = model.predict(encode(test.CleanText, vocab), batch_size=64, verbose=0)
    predicted = np.array(LABELS)[np.argmax(scores, axis=1)]
    return {
        "seed": SEED,
        "train_rows": len(train),
        "test_rows": len(test),
        "epochs": epochs,
        "tfidf_linear_svm": metrics(test.Sentiment, svm.predict(test.CleanText)),
        "transformer_from_scratch": metrics(test.Sentiment, predicted),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("cleaned_reviews.csv"))
    parser.add_argument("--limit", type=int, default=60000, help="0 uses all rows")
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.limit < 0:
        parser.error("Use at least one epoch and a nonnegative limit")
    data = pd.read_csv(args.csv, usecols=["CleanText", "Sentiment"])
    print(json.dumps(compare(data, args.limit, args.epochs), indent=2))
