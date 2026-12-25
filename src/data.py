from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_table(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    path = DATA_DIR / "parquet" / f"{name}.parquet"
    return pd.read_parquet(path, columns=columns)
