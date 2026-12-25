#!/usr/bin/env python3
"""Convert every data/raw/*.csv to data/parquet/<name>.parquet and verify row counts."""
import csv
import gc
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PARQUET_DIR = ROOT / "data" / "parquet"


def count_csv_records(path: Path, encoding: str) -> int:
    with path.open("r", encoding=encoding, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        return sum(1 for _ in reader)


def count_wc_lines(path: Path) -> int:
    out = subprocess.check_output(["wc", "-l", str(path)], text=True)
    return int(out.strip().split()[0])


def read_csv(path: Path) -> tuple[pd.DataFrame, str]:
    try:
        return pd.read_csv(path, encoding="utf-8", low_memory=False), "utf-8"
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", low_memory=False), "latin-1"


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {RAW_DIR}", file=sys.stderr)
        return 1

    rows = []
    mismatches = []
    for path in csv_files:
        print(f"[convert] {path.name} ...", flush=True)
        df, encoding = read_csv(path)
        pandas_rows = len(df)

        out_path = PARQUET_DIR / f"{path.stem}.parquet"
        df.to_parquet(out_path, index=False)
        parquet_rows = pq.ParquetFile(out_path).metadata.num_rows
        del df
        gc.collect()

        record_rows = count_csv_records(path, encoding)
        wc_rows = count_wc_lines(path) - 1
        match = pandas_rows == parquet_rows == record_rows
        if not match:
            mismatches.append(
                f"{path.name}: pandas={pandas_rows} parquet={parquet_rows} "
                f"csv_records={record_rows} wc={wc_rows}"
            )
        rows.append(
            {
                "table": path.stem,
                "csv_rows": record_rows,
                "pandas_rows": pandas_rows,
                "parquet_rows": parquet_rows,
                "wc_rows": wc_rows,
                "encoding": encoding,
                "match": match,
            }
        )

    table = pd.DataFrame(rows)
    print()
    print(table.to_string(index=False))

    if mismatches:
        print("\nROW COUNT MISMATCH:", file=sys.stderr)
        for m in mismatches:
            print(f"  {m}", file=sys.stderr)
        return 1

    print("\nAll tables match (pandas == parquet == independent CSV record count).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
