# pip install pandas numpy pyreadstat
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

# Settings for this script
BASE = Path(__file__).parent
FILE = BASE / "CY09_MS_STU_PUF.sav"
OUT = BASE / "data.csv"

COUNTRY = "ESP"          # Spain only
DOMAIN = "SCIE"          # science is the 2025 main domain
MAX_MISSING = 0.30       # drop predictors with more than 30% missing
MIN_SCHOOL_SIZE = 5      # drop schools with fewer students than this
TEST_FRAC = 0.20         # share of SCHOOLS held out for testing
SEED = 42
ADD_ALL_WLE = True       # auto-add every student-level (WLE) scale in the file

ID_COLS = ["CNT", "CNTSCHID", "CNTSTUID", "W_FSTUWT"]

# friendly name -> candidate column names (first one found in the file is used)
NUMERIC_CANDIDATES = {
    "escs":             ["ESCS"],
    "science_efficacy": ["EFFSCIE"],
    "belonging":        ["BELONG"],
    "bullied":          ["BULLIED"],
    "ict_resources":    ["ICTRES"],
}
CATEGORICAL_CANDIDATES = {
    "gender":    ["MALE", "ST004D01T"],
    "immigrant": ["IMMIG"],
    "repeat":    ["REPEAT"],
    "grade":     ["GRADE", "ST001D01T", "ST001Q01TA"],
}

# Fill in codes from the questionnaire PDF, e.g. ["ST034Q03TA", ...]
ITEM_COLS = []

# Keywords used to search column labels (printed if a variable can't be found)
KEYWORDS = ["gender", "sex", "anxiety", "growth", "math"]


# helpful function to find the first candidate column that exists in the file
def find(cands, upper2col):
    """Return the first candidate that exists in the file (case-insensitive)."""
    return next((upper2col[c.upper()] for c in cands if c.upper() in upper2col), None)


# read column names only (faster than reading the whole file)
if not FILE.exists():
    raise FileNotFoundError(f"Put {FILE.name} in the same folder as this script: {BASE}")

_, meta = pyreadstat.read_sav(str(FILE), metadataonly=True)
all_cols, labels = meta.column_names, meta.column_labels
upper2col = {c.upper(): c for c in all_cols}
label_of = dict(zip(all_cols, labels))

# resolve columns
num_map = {n: find(c, upper2col) for n, c in NUMERIC_CANDIDATES.items()}
cat_map = {n: find(c, upper2col) for n, c in CATEGORICAL_CANDIDATES.items()}
missing = [n for n, v in {**num_map, **cat_map}.items() if v is None]
num_map = {n: v for n, v in num_map.items() if v}
cat_map = {n: v for n, v in cat_map.items() if v}

id_cols = [find([c], upper2col) for c in ID_COLS]
if None in id_cols:
    bad = [c for c, f in zip(ID_COLS, id_cols) if f is None]
    raise ValueError(f"Missing ID columns: {bad}")

pv_cols = [find([f"PV{i}{DOMAIN}"], upper2col) for i in range(1, 11)]
if None in pv_cols:
    raise ValueError(f"Plausible values for {DOMAIN} not found. Try the other DOMAIN.")

# Auto-add all student-level WLE scales (skips parent-questionnaire scales)
if ADD_ALL_WLE:
    already = set(num_map.values()) | set(id_cols) | set(pv_cols)
    wle = [c for c in all_cols
           if label_of.get(c) and "(WLE)" in label_of[c]
           and "parent" not in label_of[c].lower()
           and c not in already]
    for c in wle:
        num_map[c] = c
    print(f"Auto-added {len(wle)} WLE scales:")
    for c in wle:
        print(f"  {c}: {label_of[c]}")

items = [c for c in (find([c], upper2col) for c in ITEM_COLS) if c]

print("\nFound categorical:", cat_map)
if missing:
    print("\nNOT FOUND:", missing)
    print("Columns whose labels match your keywords:")
    for kw in KEYWORDS:
        hits = [(c, l) for c, l in zip(all_cols, labels) if l and kw.lower() in l.lower()]
        for c, l in hits[:8]:
            print(f"  [{kw}] {c}: {l}")

# load only the columns we need (faster than loading everything)
use = list(dict.fromkeys(id_cols + pv_cols + list(num_map.values())
                         + list(cat_map.values()) + items))
df, _ = pyreadstat.read_sav(str(FILE), usecols=use)

rename = {v: k for k, v in {**num_map, **cat_map}.items()}
rename.update({col: f"PV{i + 1}" for i, col in enumerate(pv_cols)})
rename.update(dict(zip(id_cols, ID_COLS)))
df = df.rename(columns=rename)

num_names, cat_names = list(num_map), list(cat_map)

# keep spanish students only
df["CNT"] = df["CNT"].astype(str).str.strip()
df = df[df["CNT"] == COUNTRY].copy()
print(f"\nStudents in {COUNTRY}:", len(df))
if df.empty:
    raise ValueError("No Spanish students found.")

# clean up missingness and drop predictors with too much missing
df = df.dropna(subset=["PV1", "CNTSCHID"])

miss = df[num_names + cat_names].isna().mean().sort_values(ascending=False)
print("\nMissingness per predictor (top 15):\n", miss.head(15))

dropped = miss[miss > MAX_MISSING].index.tolist()
if dropped:
    print(f"\nDropping predictors with >{MAX_MISSING:.0%} missing:", dropped)
num_names = [c for c in num_names if c not in dropped]
cat_names = [c for c in cat_names if c not in dropped]

n_before = len(df)
df = df.dropna(subset=num_names + cat_names).copy()
print(f"n before complete-case: {n_before}, after: {len(df)}")

# drop tiny schools (useless for random effects)
size = df.groupby("CNTSCHID")["CNTSTUID"].transform("size")
df = df[size >= MIN_SCHOOL_SIZE].copy()
print(f"After dropping schools with <{MIN_SCHOOL_SIZE} students: {len(df)}")

# train/test split by school (not by student, to avoid data leakage)
rng = np.random.default_rng(SEED)
schools = df["CNTSCHID"].unique()
test_schools = rng.choice(schools, size=int(TEST_FRAC * len(schools)), replace=False)
df["split"] = np.where(df["CNTSCHID"].isin(test_schools), "test", "train")

# standarise train stats only and dummy-code categorical variables
train = df["split"] == "train"
mu, sd = df.loc[train, num_names].mean(), df.loc[train, num_names].std()
df[num_names] = (df[num_names] - mu) / sd

df = pd.get_dummies(df, columns=cat_names, prefix=cat_names, drop_first=True, dtype=int)
dummy_cols = [c for c in df.columns if any(c.startswith(k + "_") for k in cat_names)]
predictor_cols = num_names + dummy_cols

df["y"] = df["PV1"] 

# numbers of students, schools, predictors, and train/test split
print("\n--- For the Dataset section ---")
print("n students:", len(df))
print("n schools:", df["CNTSCHID"].nunique())
print("d predictors (after dummy coding):", len(predictor_cols))
print(df["split"].value_counts())
print("Students per school:\n", df.groupby("CNTSCHID").size().describe())

# save into a CSV file for later use
df.to_csv(OUT, index=False)
print(f"\nSaved cleaned Spain data to {OUT}")