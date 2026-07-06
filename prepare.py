"""
prepare.py — FIXED. DO NOT MODIFY THIS FILE.

Loads your raw Kaggle CSV, does ONE fixed train/test split (before any
cleaning happens -- that's deliberate, so no cleaning/feature-engineering
decision can ever be influenced by seeing the test target), and saves:
  - data/train.csv          (features + target, agent can use freely)
  - data/test_features.csv  (features only, agent can use freely)
  - data/test_target_LOCKED.csv  (target only -- agent must never read this)

Run once manually: python prepare.py
"""

import os

import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from config import RAW_DATA_PATH, RANDOM_SEED, TARGET_COLUMN, TEST_SIZE

TEST_TARGET_FILE = "data/test_target_LOCKED.csv"


def prepare_data():
    if not os.path.exists(RAW_DATA_PATH):
        raise FileNotFoundError(
            f"Couldn't find {RAW_DATA_PATH}. Download your Kaggle dataset "
            f"and save it there first (see README.md)."
        )

    df = pd.read_csv(RAW_DATA_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"TARGET_COLUMN='{TARGET_COLUMN}' not found in {RAW_DATA_PATH}. "
            f"Available columns: {list(df.columns)}. Fix config.py."
        )

    print(f"Loaded {RAW_DATA_PATH}: {df.shape[0]} rows, {df.shape[1]} columns")

    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    test_features = test_df.drop(columns=[TARGET_COLUMN])
    test_target = test_df[[TARGET_COLUMN]]

    os.makedirs("data", exist_ok=True)
    train_df.to_csv("data/train.csv", index=False)
    test_features.to_csv("data/test_features.csv", index=False)
    test_target.to_csv(TEST_TARGET_FILE, index=False)

    print(f"train.csv: {train_df.shape[0]} rows -> data/train.csv")
    print(f"test_features.csv: {test_features.shape[0]} rows -> data/test_features.csv")
    print(f"test target LOCKED -> {TEST_TARGET_FILE} (agent must never read this)")


def evaluate(train_and_predict_fn):
    """
    train_and_predict_fn(train_df, test_features_df) -> array-like predictions
    Fits/predicts fresh every call (no hidden state carried between runs),
    scored against the locked test target with R^2.
    """
    train_df = pd.read_csv("data/train.csv")
    test_features_df = pd.read_csv("data/test_features.csv")
    test_target = pd.read_csv(TEST_TARGET_FILE)[TARGET_COLUMN].values

    preds = train_and_predict_fn(train_df.copy(), test_features_df.copy())

    assert len(preds) == len(test_target), (
        f"train_and_predict must return one prediction per test row "
        f"({len(test_target)} expected, got {len(preds)})"
    )

    r2 = r2_score(test_target, preds)
    return {"r2": round(float(r2), 4)}


if __name__ == "__main__":
    prepare_data()
