#!/usr/bin/env python3
"""Create data/folds.csv with 5 stratified folds from application_train."""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "parquet" / "application_train.parquet"
FOLDS_PATH = ROOT / "data" / "folds.csv"


def main() -> int:
    df = pd.read_parquet(TRAIN_PATH, columns=["SK_ID_CURR", "TARGET"])

    if df["SK_ID_CURR"].isna().any():
        print("SK_ID_CURR contains nulls", file=sys.stderr)
        return 1
    if df["SK_ID_CURR"].duplicated().any():
        print("SK_ID_CURR contains duplicates in application_train", file=sys.stderr)
        return 1

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = pd.Series(-1, index=df.index, dtype="int64")
    for fold, (_, val_idx) in enumerate(skf.split(df, df["TARGET"])):
        folds.iloc[val_idx] = fold

    out = pd.DataFrame({"SK_ID_CURR": df["SK_ID_CURR"], "fold": folds})

    if len(out) != len(df):
        print("Row count changed while making folds", file=sys.stderr)
        return 1
    if out["SK_ID_CURR"].duplicated().any():
        print("SK_ID_CURR is not unique in folds", file=sys.stderr)
        return 1
    if out["SK_ID_CURR"].nunique() != len(df):
        print("Not every SK_ID_CURR appears exactly once", file=sys.stderr)
        return 1
    if sorted(out["fold"].unique().tolist()) != [0, 1, 2, 3, 4]:
        print("Folds are not exactly 0..4", file=sys.stderr)
        return 1

    summary = (
        out.assign(TARGET=df["TARGET"].values)
        .groupby("fold")
        .agg(n_rows=("SK_ID_CURR", "size"), n_bad=("TARGET", "sum"))
    )
    summary["bad_rate"] = summary["n_bad"] / summary["n_rows"]
    print(summary.to_string())
    print(f"\nTotal rows: {len(out)}, unique SK_ID_CURR: {out['SK_ID_CURR'].nunique()}")

    spread = summary["bad_rate"].max() - summary["bad_rate"].min()
    if spread > 0.01:
        print(f"Bad rate spread across folds too large: {spread:.4f}", file=sys.stderr)
        return 1

    out.to_csv(FOLDS_PATH, index=False)
    print(f"Wrote {FOLDS_PATH} ({len(out)} rows), bad rate spread {spread:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
