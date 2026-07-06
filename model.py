"""
model.py — THE ONLY FILE YOU EDIT. Everything is fair game: missing value
handling, outlier handling, encoding categorical columns, scaling, feature
engineering, and choice of model (linear regression, random forest,
gradient boosting, SVR, anything from scikit-learn).

Must define:
  train_and_predict(train_df, test_features_df) -> array-like of predictions

train_df includes the target column (see config.py for its name).
test_features_df does NOT include the target -- that's the whole point.
Fit everything (scalers, encoders, the model itself) using ONLY train_df.
Never read data/test_target_LOCKED.csv from anywhere.

Run directly with:  python model.py
This is the ONLY command you run per experiment. It trains, predicts,
scores, and prints a results block -- nothing else happens automatically.
There is NO keep/revert logic in this file. That decision is yours to
make by hand, using git, after reading the printed score. See program.md.
"""

import time

import pandas as pd

import prepare
from config import TARGET_COLUMN


# ============================================================
# STARTER BASELINE — intentionally naive. Improve this function.
# ============================================================
def train_and_predict(train_df: pd.DataFrame, test_features_df: pd.DataFrame):
    # naive baseline: always predict the mean of the training target,
    # ignoring every feature. This is what R^2 = 0 looks like.
    mean_target = train_df[TARGET_COLUMN].mean()
    return [mean_target] * len(test_features_df)


# ============================================================
# Do not edit below this line. This just runs the experiment once and
# prints the result -- it does not decide whether to keep it.
# ============================================================
if __name__ == "__main__":
    t0 = time.perf_counter()
    result = prepare.evaluate(train_and_predict)
    runtime_seconds = round(time.perf_counter() - t0, 2)

    print("---")
    print(f"r2:               {result['r2']:.4f}")
    print(f"runtime_seconds:  {runtime_seconds}")
    print("---")
