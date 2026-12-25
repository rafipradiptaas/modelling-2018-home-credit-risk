#!/usr/bin/env python3
"""Tahap 1 (EDA) - Home Credit Default Risk.

Menghitung semua angka EDA dan menulis semua plot, tanpa training model apa pun.
Hanya membaca data/ (read-only). Reproducible: jalankan `python3 experiments/eda.py`.

Output:
  - angka-angka EDA dicetak ke stdout (dipakai untuk menulis reports/eda.md)
  - plot ditulis ke reports/figures/eda_*.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PARQUET = DATA / "parquet"
FIGDIR = ROOT / "reports" / "figures"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 110,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.autolayout": True,
    }
)


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def sub(title: str) -> None:
    print("\n--- " + title + " ---")


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def bad_rate_table(df: pd.DataFrame, group_col: str, target: str = "TARGET"):
    """Return DataFrame n, n_bad, bad_rate per group (missing as own group)."""
    g = df.groupby(group_col, dropna=False, observed=False)[target].agg(n="size", n_bad="sum")
    g["bad_rate"] = g["n_bad"] / g["n"]
    return g.reset_index()


def column_null_counts(path: Path, columns: list[str]) -> dict[str, tuple[int, int]]:
    """Count nulls per column without materialising the whole table."""
    f = pq.ParquetFile(path)
    res: dict[str, tuple[int, int]] = {}
    for col in columns:
        nulls = 0
        total = 0
        for i in range(f.num_row_groups):
            arr = f.read_row_group(i, columns=[col]).column(0)
            nulls += arr.null_count
            total += len(arr)
        res[col] = (nulls, total)
    return res


def quantile_bins(s: pd.Series, n: int = 10) -> tuple[np.ndarray, list[str]]:
    """Robust quantile edges (drops duplicate percentiles)."""
    edges = np.unique(np.nanpercentile(s.dropna(), np.linspace(0, 100, n + 1)))
    labels = [f"{edges[i]:.0f}-{edges[i + 1]:.0f}" for i in range(len(edges) - 1)]
    return edges, labels


EPS = 1e-4


def psi_from_counts(p_train: np.ndarray, p_test: np.ndarray, eps: float = EPS) -> float:
    """PSI dari dua distribusi probabilitas. Bin kosong diberi epsilon (default 1e-4)."""
    p_train = np.where(p_train <= 0, eps, p_train)
    p_test = np.where(p_test <= 0, eps, p_test)
    return float(np.sum((p_test - p_train) * np.log(p_test / p_train)))


def compute_psi_numeric(train: pd.Series, test: pd.Series, n: int = 10, eps: float = EPS) -> float:
    """PSI numerik: n quantile bin dari train + 1 bin 'missing' (bukan di-drop)."""
    tr = train.astype(float)
    te = test.astype(float)
    tr_nm = tr[~tr.isna()]
    edges = np.unique(np.percentile(tr_nm, np.linspace(0, 100, n + 1)))
    if len(edges) < 2:
        return float("nan")
    tr_c = np.clip(tr_nm, edges[0], edges[-1])
    te_nm = te[~te.isna()]
    te_c = np.clip(te_nm, edges[0], edges[-1])
    tr_counts = np.append(np.histogram(tr_c, bins=edges)[0], int(tr.isna().sum()))
    te_counts = np.append(np.histogram(te_c, bins=edges)[0], int(te.isna().sum()))
    return psi_from_counts(tr_counts / tr_counts.sum(), te_counts / te_counts.sum(), eps)


def compute_psi_categorical(
    train: pd.Series, test: pd.Series, eps: float = EPS, rare_thresh: float = 0.01
) -> tuple[float, list[str]]:
    """PSI kategorik: tiap level + 1 bin 'missing'. Level langka (<1% di train) digabung ke 'OTHER'."""
    def keymap(lv) -> str:
        return "__missing__" if pd.isna(lv) else str(lv)

    tr_d: dict[str, float] = {}
    te_d: dict[str, float] = {}
    for lv, v in train.value_counts(dropna=False).items():
        tr_d[keymap(lv)] = tr_d.get(keymap(lv), 0) + v
    for lv, v in test.value_counts(dropna=False).items():
        te_d[keymap(lv)] = te_d.get(keymap(lv), 0) + v

    tr_total = sum(tr_d.values())
    te_total = sum(te_d.values())
    rare = [k for k in tr_d if k != "__missing__" and tr_d[k] / tr_total < rare_thresh]
    if rare:
        other_tr = sum(tr_d.pop(k, 0) for k in rare)
        other_te = sum(te_d.pop(k, 0) for k in rare)
        tr_d["__OTHER__"] = other_tr
        te_d["__OTHER__"] = te_d.get("__OTHER__", 0) + other_te

    keys = sorted(set(tr_d) | set(te_d))
    p_tr = np.array([tr_d.get(k, 0) / tr_total for k in keys])
    p_te = np.array([te_d.get(k, 0) / te_total for k in keys])
    labels = [("missing" if k == "__missing__" else ("OTHER" if k == "__OTHER__" else k)) for k in keys]
    return psi_from_counts(p_tr, p_te, eps), labels


def savefig(fig, name: str) -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    path = FIGDIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    kb = path.stat().st_size / 1024
    print(f"  [fig] {name} ({kb:.0f} KB)")


# --------------------------------------------------------------------------- #
# Load application tables
# --------------------------------------------------------------------------- #
tr = pd.read_parquet(PARQUET / "application_train.parquet")
te = pd.read_parquet(PARQUET / "application_test.parquet")

N_TRAIN = len(tr)
N_TEST = len(te)
TRAIN_IDS = set(tr["SK_ID_CURR"])
TEST_IDS = set(te["SK_ID_CURR"])

# =========================================================================== #
# 1. PETA TABEL
# =========================================================================== #
section("1. PETA TABEL")

bureau = pd.read_parquet(
    PARQUET / "bureau.parquet",
    columns=["SK_ID_CURR", "SK_ID_BUREAU", "DAYS_CREDIT_ENDDATE", "AMT_CREDIT_SUM_DEBT",
             "AMT_CREDIT_SUM_LIMIT", "CREDIT_ACTIVE"],
)
bureau_balance_sk = pd.read_parquet(PARQUET / "bureau_balance.parquet",
                                    columns=["SK_ID_BUREAU"])["SK_ID_BUREAU"]
prev = pd.read_parquet(PARQUET / "previous_application.parquet")
pos_sk = pd.read_parquet(PARQUET / "POS_CASH_balance.parquet",
                         columns=["SK_ID_CURR", "SK_ID_PREV"])
inst_sk = pd.read_parquet(PARQUET / "installments_payments.parquet",
                          columns=["SK_ID_CURR", "SK_ID_PREV"])
cc_sk = pd.read_parquet(PARQUET / "credit_card_balance.parquet",
                        columns=["SK_ID_CURR", "SK_ID_PREV"])

# row counts
rows = {
    "application_train": N_TRAIN,
    "application_test": N_TEST,
    "bureau": len(bureau),
    "bureau_balance": len(bureau_balance_sk),
    "previous_application": len(prev),
    "POS_CASH_balance": len(pos_sk),
    "installments_payments": len(inst_sk),
    "credit_card_balance": len(cc_sk),
}

# unique keys
uniq = {
    "application_train SK_ID_CURR": tr["SK_ID_CURR"].nunique(),
    "application_test SK_ID_CURR": te["SK_ID_CURR"].nunique(),
    "bureau SK_ID_BUREAU": bureau["SK_ID_BUREAU"].nunique(),
    "bureau SK_ID_CURR": bureau["SK_ID_CURR"].nunique(),
    "bureau_balance SK_ID_BUREAU": bureau_balance_sk.nunique(),
    "previous_application SK_ID_PREV": prev["SK_ID_PREV"].nunique(),
    "previous_application SK_ID_CURR": prev["SK_ID_CURR"].nunique(),
    "POS_CASH_balance SK_ID_PREV": pos_sk["SK_ID_PREV"].nunique(),
    "POS_CASH_balance SK_ID_CURR": pos_sk["SK_ID_CURR"].nunique(),
    "installments SK_ID_PREV": inst_sk["SK_ID_PREV"].nunique(),
    "installments SK_ID_CURR": inst_sk["SK_ID_CURR"].nunique(),
    "credit_card_balance SK_ID_PREV": cc_sk["SK_ID_PREV"].nunique(),
    "credit_card_balance SK_ID_CURR": cc_sk["SK_ID_CURR"].nunique(),
}

print("Row counts:")
for k, v in rows.items():
    print(f"  {k:<26} {v:>12,}")

print("\nUnique keys:")
for k, v in uniq.items():
    print(f"  {k:<34} {v:>12,}")

# % of applicants with >=1 row (train & test), mapped via SK_ID_CURR
bureau_train = set(bureau["SK_ID_CURR"])
bureau_test_prev = set(prev["SK_ID_CURR"])
prev_train = bureau_test_prev & TRAIN_IDS
prev_test = bureau_test_prev & TEST_IDS

# bureau_balance -> bureau -> SK_ID_CURR
bureau_id_to_curr = bureau[["SK_ID_BUREAU", "SK_ID_CURR"]].drop_duplicates()
bb_curr = pd.DataFrame({"SK_ID_BUREAU": bureau_balance_sk.unique()})
bb_curr = bb_curr.merge(bureau_id_to_curr, on="SK_ID_BUREAU", how="inner")
bb_curr_train = set(bb_curr["SK_ID_CURR"]) & TRAIN_IDS
bb_curr_test = set(bb_curr["SK_ID_CURR"]) & TEST_IDS

coverage = [
    ("bureau", set(bureau["SK_ID_CURR"]) & TRAIN_IDS, set(bureau["SK_ID_CURR"]) & TEST_IDS),
    ("bureau_balance", bb_curr_train, bb_curr_test),
    ("previous_application", prev_train, prev_test),
    ("POS_CASH_balance", set(pos_sk["SK_ID_CURR"]) & TRAIN_IDS, set(pos_sk["SK_ID_CURR"]) & TEST_IDS),
    ("installments_payments", set(inst_sk["SK_ID_CURR"]) & TRAIN_IDS, set(inst_sk["SK_ID_CURR"]) & TEST_IDS),
    ("credit_card_balance", set(cc_sk["SK_ID_CURR"]) & TRAIN_IDS, set(cc_sk["SK_ID_CURR"]) & TEST_IDS),
]
print("\n% applicants with >=1 row (train / test):")
for name, tr_set, te_set in coverage:
    print(f"  {name:<24} train={len(tr_set)/N_TRAIN*100:5.2f}%  test={len(te_set)/N_TEST*100:5.2f}%")

print("\nJoin diagram (text):")
print(
    """
application_train/test (SK_ID_CURR)
  |-- bureau (SK_ID_CURR, 1..n; key SK_ID_BUREAU)
  |      `-- bureau_balance (SK_ID_BUREAU, 1..n)
  `-- previous_application (SK_ID_CURR, 1..n; key SK_ID_PREV)
         |-- POS_CASH_balance      (SK_ID_PREV, 1..n)
         |-- installments_payments (SK_ID_PREV, 1..n)
         `-- credit_card_balance   (SK_ID_PREV, 1..n)
""".strip()
)

# =========================================================================== #
# 2. TARGET
# =========================================================================== #
section("2. TARGET PROPORTION (application_train)")
tc = tr["TARGET"].value_counts().sort_index()
for k, v in tc.items():
    print(f"  TARGET={k}: {v:,} ({v/N_TRAIN*100:.2f}%)")

# =========================================================================== #
# 3. MISSING VALUES
# =========================================================================== #
section("3. MISSING VALUES (application_train)")
miss = tr.isna().mean().sort_values(ascending=False)
miss = miss[miss > 0]
print(f"columns with any missing: {len(miss)} / {tr.shape[1]}")
print(f"columns with >50% missing: {(miss > 0.5).sum()}")
print("\nTop 20 columns by % missing:")
for c, v in miss.head(20).items():
    print(f"  {c:<32} {v*100:6.2f}%")

# missing note in history tables (via pyarrow, minimal columns)
sub("Missing in history tables (null counts)")
history_null = {
    "bureau": ["AMT_ANNUITY", "AMT_CREDIT_SUM_LIMIT", "DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT"],
    "bureau_balance": ["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
    "previous_application": ["AMT_ANNUITY", "RATE_INTEREST_PRIMARY", "AMT_GOODS_PRICE", "CNT_PAYMENT"],
    "POS_CASH_balance": ["SK_ID_PREV", "NAME_CONTRACT_STATUS", "CNT_INSTALMENT_FUTURE"],
    "installments_payments": ["DAYS_ENTRY_PAYMENT", "AMT_PAYMENT"],
    "credit_card_balance": ["AMT_DRAWINGS_ATM_CURRENT", "AMT_PAYMENT_CURRENT", "CNT_INSTALMENT_MATURE_CUM"],
}
for tbl, cols in history_null.items():
    cn = column_null_counts(PARQUET / f"{tbl}.parquet", cols)
    n_rows = rows[tbl]
    line = "  " + tbl + ": " + "; ".join(
        f"{c}={n}/{n_rows} nulls" for c, (n, _) in cn.items() if n > 0
    )
    print(line if any(n > 0 for n, _ in cn.values()) else f"  {tbl}: (no nulls in checked columns)")

# =========================================================================== #
# 4. NILAI ANEH
# =========================================================================== #
section("4. NILAI ANEH")

sub("4a. DAYS_EMPLOYED == 365243")
de = tr["DAYS_EMPLOYED"]
m = de == 365243
print(f"  count={m.sum():,}  pct={m.mean()*100:.2f}%")
print(f"  bad_rate 365243={tr.loc[m,'TARGET'].mean():.4f}  vs others={tr.loc[~m,'TARGET'].mean():.4f}")
print("  NAME_INCOME_TYPE of those rows:")
for k, v in tr.loc[m, "NAME_INCOME_TYPE"].value_counts(dropna=False).items():
    print(f"    {k}: {v:,}")

sub("4b. 365243 in other DAYS_* columns (previous_application)")
for c in prev.columns:
    if c.startswith("DAYS"):
        cnt = (prev[c] == 365243).sum()
        if cnt > 0:
            print(f"  {c:<26} 365243 count={cnt:>9,}  ({cnt/len(prev)*100:.2f}% of rows)")

sub("4c. CODE_GENDER XNA (application_train)")
print(f"  CODE_GENDER == 'XNA': {(tr['CODE_GENDER'] == 'XNA').sum()}")

sub("4d. AMT_INCOME_TOTAL outliers")
print(f"  max={tr['AMT_INCOME_TOTAL'].max():,}")
print(f"  p99={tr['AMT_INCOME_TOTAL'].quantile(0.99):,.0f}  p99.9={tr['AMT_INCOME_TOTAL'].quantile(0.999):,.0f}")
print(f"  rows > 1e6: {(tr['AMT_INCOME_TOTAL'] > 1_000_000).sum()}")

sub("4e. Odd values in bureau")
print(f"  DAYS_CREDIT_ENDDATE > 10000 (far future): {(bureau['DAYS_CREDIT_ENDDATE'] > 10000).sum():,}")
print(f"    max DAYS_CREDIT_ENDDATE={bureau['DAYS_CREDIT_ENDDATE'].max():.0f} days (~{bureau['DAYS_CREDIT_ENDDATE'].max()/365.25:.0f} yrs)")
print(f"  AMT_CREDIT_SUM_DEBT < 0: {(bureau['AMT_CREDIT_SUM_DEBT'] < 0).sum():,}")
print(f"  AMT_CREDIT_SUM_LIMIT < 0: {(bureau['AMT_CREDIT_SUM_LIMIT'] < 0).sum():,}")
print(f"  CREDIT_ACTIVE values: {bureau['CREDIT_ACTIVE'].value_counts(dropna=False).to_dict()}")

sub("4f. 'XNA' / 'XAP' category codes")
for label, df in [("application_train", tr), ("previous_application", prev)]:
    hits = {}
    for c in df.select_dtypes(include="object").columns:
        vc = df[c].value_counts(dropna=False)
        x = {k: v for k, v in vc.items() if isinstance(k, str) and ("XNA" in k or "XAP" in k)}
        if x:
            hits[c] = x
    if hits:
        print(f"  [{label}]")
        for c, x in hits.items():
            print(f"    {c}: {x}")

# =========================================================================== #
# 5. BAD RATE BY GROUP
# =========================================================================== #
section("5. BAD RATE BY GROUP (n, n_bad, bad_rate)")

sub("5a. AMT_INCOME_TOTAL (deciles)")
edges, labels = quantile_bins(tr["AMT_INCOME_TOTAL"], 10)
tr["income_dec"] = pd.cut(tr["AMT_INCOME_TOTAL"], bins=edges, labels=labels, include_lowest=True)
print(bad_rate_table(tr, "income_dec").to_string(index=False))

sub("5b. OCCUPATION_TYPE (missing as own group)")
print(bad_rate_table(tr, "OCCUPATION_TYPE").sort_values("bad_rate", ascending=False).to_string(index=False))

sub("5b2. OCCUPATION_TYPE missing: pensiunan vs bukan pensiunan")
occ_missing = tr[tr["OCCUPATION_TYPE"].isna()].copy()
occ_missing["grp"] = np.where(
    occ_missing["NAME_INCOME_TYPE"] == "Pensioner",
    "missing - Pensioner",
    "missing - bukan pensiunan",
)
print(bad_rate_table(occ_missing, "grp").to_string(index=False))

sub("5c. NAME_EDUCATION_TYPE")
print(bad_rate_table(tr, "NAME_EDUCATION_TYPE").sort_values("bad_rate", ascending=False).to_string(index=False))

sub("5d. umur dari DAYS_BIRTH (SENSITIVE - rule 6)")
tr["age"] = (-tr["DAYS_BIRTH"] / 365.25)
age_bins = list(range(20, 71, 5))
age_labels = [f"{a}-{a+5}" for a in age_bins[:-1]]
tr["age_bin"] = pd.cut(tr["age"], bins=age_bins, labels=age_labels, right=False)
age_tbl = bad_rate_table(tr, "age_bin").sort_values("age_bin")
print(age_tbl.to_string(index=False))
print(f"  (age range: {tr['age'].min():.0f} - {tr['age'].max():.0f})")

sub("5e. EXT_SOURCE_1/2/3 (deciles + missing) - origin unexplained (rule 7)")
ext_edge_info: dict[str, str] = {}
for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
    edges, _ = quantile_bins(tr[c], 10)
    dlabels = [f"D{i+1}" for i in range(len(edges) - 1)]
    tmp = tr[[c, "TARGET"]].copy()
    tmp["grp"] = pd.cut(tmp[c], bins=edges, labels=dlabels, include_lowest=True).astype(object)
    tmp.loc[tmp[c].isna(), "grp"] = "missing"
    t = bad_rate_table(tmp, "grp").rename(columns={"grp": "bin"})
    t["bin"] = pd.Categorical(t["bin"], categories=dlabels + ["missing"], ordered=True)
    t = t.sort_values("bin")
    print(f"\n  {c}:")
    print(t.to_string(index=False))
    edges_str = "[" + ", ".join(f"{e:.3f}" for e in edges) + "]"
    ext_edge_info[c] = edges_str
    print(f"    decile edges (3 dec): {edges_str}")
    print(f"    mean={tr[c].mean():.3f}  median={tr[c].median():.3f}  min={tr[c].min():.3f}  max={tr[c].max():.3f}")

# =========================================================================== #
# 6. BUREAU RECORD PRESENCE
# =========================================================================== #
section("6. BAD RATE BY BUREAU RECORD PRESENCE")
tr["has_bureau"] = tr["SK_ID_CURR"].isin(bureau_train)
hb = bad_rate_table(tr, "has_bureau")
print(hb.to_string(index=False))

bureau_counts = bureau.groupby("SK_ID_CURR").size().rename("n_bureau").reset_index()
tr = tr.merge(bureau_counts, on="SK_ID_CURR", how="left")
tr["n_bureau"] = tr["n_bureau"].fillna(0)
bins = [-1, 0, 1, 3, 5, 10, 20, 50, 100, 500, 10_000]
blabels = ["0", "1", "2-3", "4-5", "6-10", "11-20", "21-50", "51-100", "101-500", ">500"]
tr["bureau_bin"] = pd.cut(tr["n_bureau"], bins=bins, labels=blabels, right=True)
sub("By number of bureau records (bins)")
print(bad_rate_table(tr, "bureau_bin").to_string(index=False))

sub("6b. Bureau vs no bureau per age bin (n, n_bad, bad_rate)")
bt = (
    tr.groupby(["age_bin", "has_bureau"], observed=False)["TARGET"]
    .agg(n="size", n_bad="sum")
    .reset_index()
)
bt["bad_rate"] = bt["n_bad"] / bt["n"]
piv = bt.pivot(index="age_bin", columns="has_bureau", values=["n", "n_bad", "bad_rate"])
piv.columns = ["_".join(map(str, c)).replace("False", "tidak").replace("True", "punya") for c in piv.columns]
piv = piv.reindex(sorted(piv.index, key=lambda x: (pd.isna(x), x)))
piv["diff_pp"] = (piv["bad_rate_tidak"] - piv["bad_rate_punya"]) * 100
print(piv.to_string(float_format=lambda x: f"{x:,.4f}"))
print("  (diff_pp = bad_rate tidak-punya - bad_rate punya, dalam percentage point)")

# =========================================================================== #
# 7. TRAIN vs TEST
# =========================================================================== #
section("7. TRAIN vs TEST DISTRIBUTION")

# DAYS_EMPLOYED: 365243 -> NaN sebelum statistik & PSI
tr["DAYS_EMPLOYED_CLEAN"] = tr["DAYS_EMPLOYED"].replace(365243, np.nan)
te["DAYS_EMPLOYED_CLEAN"] = te["DAYS_EMPLOYED"].replace(365243, np.nan)
de365_tr = (tr["DAYS_EMPLOYED"] == 365243).mean() * 100
de365_te = (te["DAYS_EMPLOYED"] == 365243).mean() * 100
print(f"\nDAYS_EMPLOYED == 365243 share: train={de365_tr:.2f}%  test={de365_te:.2f}%")
print("  (untuk mean/median/PSI, DAYS_EMPLOYED dihitung dengan 365243 diganti NaN)")

num_cols = ["AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY", "DAYS_BIRTH",
            "DAYS_EMPLOYED_CLEAN", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
num_display = {
    "DAYS_EMPLOYED_CLEAN": "DAYS_EMPLOYED (365243->NaN)",
}


def fmt_num(c: str, v: float) -> str:
    if c.startswith("EXT_SOURCE"):
        return f"{v:.3f}"
    return f"{v:,.0f}"


print("\nNumeric: mean / median (train vs test) + PSI (10 quantile bins + missing bin)")
psi_rows = []
for c in num_cols:
    trs, tes = tr[c], te[c]
    trm, tem = trs.mean(), tes.mean()
    trmed, temed = trs.median(), tes.median()
    trmiss, temiss = trs.isna().mean(), tes.isna().mean()
    p = compute_psi_numeric(trs, tes)
    disp = num_display.get(c, c)
    psi_rows.append((c, trm, tem, trmed, temed, trmiss, temiss, p))
    flags = []
    if p > 0.1:
        flags.append("PSI>0.1")
    if p > 0.25:
        flags.append("PSI>0.25")
    fl = "  <-- " + ", ".join(flags) if flags else ""
    print(f"  {disp:<28} mean {fmt_num(c, trm):>12} vs {fmt_num(c, tem):>12} | "
          f"median {fmt_num(c, trmed):>12} vs {fmt_num(c, temed):>12} | "
          f"miss {trmiss*100:5.2f}% vs {temiss*100:5.2f}% | PSI={p:.4f}{fl}")

cat_psi_cols = [c for c in tr.columns if c in te.columns and tr[c].dtype == object]
print(f"\nCategorical PSI ({len(cat_psi_cols)} kolom object dtype, tiap level + missing, "
      f"level <1% di train -> OTHER, epsilon={EPS}):")
cat_psi_rows = []
for c in cat_psi_cols:
    p, labels = compute_psi_categorical(tr[c], te[c])
    trmiss, temiss = tr[c].isna().mean() * 100, te[c].isna().mean() * 100
    cat_psi_rows.append((c, p, trmiss, temiss))
cat_psi_df = pd.DataFrame(cat_psi_rows, columns=["col", "psi", "miss_train", "miss_test"]).sort_values(
    "psi", ascending=False
)
for _, r in cat_psi_df.iterrows():
    flags = []
    if r["psi"] > 0.1:
        flags.append("PSI>0.1")
    if r["psi"] > 0.25:
        flags.append("PSI>0.25")
    fl = "  <-- " + ", ".join(flags) if flags else ""
    print(f"  {r['col']:<32} PSI={r['psi']:.4f}  miss {r['miss_train']:5.2f}% vs {r['miss_test']:5.2f}%{fl}")

print("\nCategorical: top proportion diffs (train - test) per level:")
cat_disp_cols = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_EDUCATION_TYPE",
                 "NAME_FAMILY_STATUS", "NAME_INCOME_TYPE", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE"]
for c in cat_disp_cols:
    a = tr[c].value_counts(normalize=True, dropna=False).rename("train")
    b = te[c].value_counts(normalize=True, dropna=False).rename("test")
    comp = pd.concat([a, b], axis=1).fillna(0)
    comp["diff"] = comp["train"] - comp["test"]
    comp = comp.sort_values("diff", key=lambda s: s.abs(), ascending=False)
    print(f"\n  {c} (train missing={tr[c].isna().mean()*100:.2f}% vs test {te[c].isna().mean()*100:.2f}%):")
    for level, row in comp.head(4).iterrows():
        print(f"    {level!r:<24} train={row['train']*100:5.2f}%  test={row['test']*100:5.2f}%  diff={row['diff']*100:+5.2f}%")

# =========================================================================== #
# PLOTS
# =========================================================================== #
section("PLOTS (reports/figures/eda_*.png)")

# 1. missing values
fig, ax = plt.subplots(figsize=(7, 6))
top = miss.head(20)[::-1]
ax.barh(top.index, top.values * 100)
ax.set_xlabel("% missing")
ax.set_title("application_train: 20 kolom dengan missing terbanyak")
savefig(fig, "eda_missing_application.png")

# 2. income deciles bad rate
inc_t = bad_rate_table(tr, "income_dec").sort_values("income_dec")
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(inc_t["income_dec"].astype(str), inc_t["bad_rate"] * 100)
ax.axhline(tr["TARGET"].mean() * 100, color="red", ls="--", label="overall")
ax.set_xlabel("AMT_INCOME_TOTAL (deciles)")
ax.set_ylabel("bad rate %")
ax.set_title("Bad rate per income decile")
ax.tick_params(axis="x", rotation=45)
ax.legend()
savefig(fig, "eda_bad_rate_income.png")

# 3. occupation
occ_t = bad_rate_table(tr, "OCCUPATION_TYPE").sort_values("bad_rate")
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(occ_t["OCCUPATION_TYPE"].astype(str), occ_t["bad_rate"] * 100)
ax.set_xlabel("bad rate %")
ax.set_title("Bad rate per OCCUPATION_TYPE")
savefig(fig, "eda_bad_rate_occupation.png")

# 4. education
edu_t = bad_rate_table(tr, "NAME_EDUCATION_TYPE").sort_values("bad_rate", ascending=False)
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(edu_t["NAME_EDUCATION_TYPE"].astype(str), edu_t["bad_rate"] * 100)
ax.set_xlabel("NAME_EDUCATION_TYPE")
ax.set_ylabel("bad rate %")
ax.set_title("Bad rate per education level")
savefig(fig, "eda_bad_rate_education.png")

# 5. age bins
age_sorted = age_tbl.dropna().sort_values("age_bin")
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(age_sorted["age_bin"].astype(str), age_sorted["bad_rate"] * 100)
ax.axhline(tr["TARGET"].mean() * 100, color="red", ls="--", label="overall")
ax.set_xlabel("age (years)")
ax.set_ylabel("bad rate %")
ax.set_title("Bad rate per age bin")
ax.legend()
savefig(fig, "eda_bad_rate_age.png")

# 6. ext source deciles (3 subplots)
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, c in zip(axes, ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]):
    edges, _ = quantile_bins(tr[c], 10)
    dlabels = [f"D{i+1}" for i in range(len(edges) - 1)]
    tmp = tr[[c, "TARGET"]].copy()
    tmp["grp"] = pd.cut(tmp[c], bins=edges, labels=dlabels, include_lowest=True).astype(object)
    tmp.loc[tmp[c].isna(), "grp"] = "missing"
    t = bad_rate_table(tmp, "grp")
    cats = dlabels + ["missing"]
    t["grp"] = pd.Categorical(t["grp"], categories=cats, ordered=True)
    t = t.sort_values("grp")
    ax.bar(range(len(t)), t["bad_rate"] * 100)
    ax.set_title(c)
    ax.set_ylabel("bad rate %")
    ax.set_xticks(range(len(t)))
    ax.set_xticklabels(t["grp"], rotation=45, fontsize=7)
    ax.axhline(tr["TARGET"].mean() * 100, color="red", ls="--")
fig.suptitle("Bad rate per EXT_SOURCE decile (D1..D10, 'missing')")
savefig(fig, "eda_bad_rate_ext_source.png")

# 7. bureau presence
hb_plot = bad_rate_table(tr, "has_bureau")
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["no bureau", "has bureau"], hb_plot["bad_rate"] * 100)
ax.set_ylabel("bad rate %")
ax.set_title("Bad rate by bureau record presence")
for i, (_, r) in enumerate(hb_plot.iterrows()):
    ax.text(i, r["bad_rate"] * 100 + 0.2, f"n={r['n']:,}", ha="center", fontsize=9)
savefig(fig, "eda_bad_rate_bureau.png")

# 8. PSI (numeric, 10 quantile bins + missing bin)
psi_df = pd.DataFrame(psi_rows, columns=["col", "tr_mean", "te_mean", "tr_med", "te_med",
                                         "tr_miss", "te_miss", "psi"]).sort_values("psi")
psi_df["label"] = psi_df["col"].replace({"DAYS_EMPLOYED_CLEAN": "DAYS_EMPLOYED"})
fig, ax = plt.subplots(figsize=(7, 4))
colors = ["red" if p > 0.1 else "steelblue" for p in psi_df["psi"]]
ax.barh(psi_df["label"], psi_df["psi"], color=colors)
ax.axvline(0.1, color="red", ls="--", label="PSI=0.1")
ax.axvline(0.25, color="darkred", ls=":", label="PSI=0.25")
ax.set_xlabel("PSI (train vs test)")
ax.set_title("Population Stability Index per kolom numerik (bin + missing)")
ax.legend()
savefig(fig, "eda_psi_numeric.png")

# 8b. PSI categorical
cat_psi_df_sorted = cat_psi_df.sort_values("psi")
fig, ax = plt.subplots(figsize=(7, 6))
colors = ["red" if p > 0.1 else "steelblue" for p in cat_psi_df_sorted["psi"]]
ax.barh(cat_psi_df_sorted["col"], cat_psi_df_sorted["psi"], color=colors)
ax.axvline(0.1, color="red", ls="--", label="PSI=0.1")
ax.axvline(0.25, color="darkred", ls=":", label="PSI=0.25")
ax.set_xlabel("PSI (train vs test)")
ax.set_title("PSI per kolom kategorik (level + missing)")
ax.legend()
savefig(fig, "eda_psi_categorical.png")

# 9. DAYS_EMPLOYED histogram
fig, ax = plt.subplots(figsize=(7, 4))
d = tr["DAYS_EMPLOYED"].clip(lower=-20000, upper=20000)
ax.hist(d, bins=80)
ax.set_xlabel("DAYS_EMPLOYED (clipped to [-20000, 20000])")
ax.set_ylabel("count")
ax.set_title("DAYS_EMPLOYED distribution (365243 code excluded from clip view)")
ax.text(0.02, 0.95, f"365243 count: {(tr['DAYS_EMPLOYED']==365243).sum():,}",
        transform=ax.transAxes, fontsize=9, va="top")
savefig(fig, "eda_days_employed.png")

print("\nEDA selesai.")
