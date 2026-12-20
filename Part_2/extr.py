
import json
from pathlib import Path

import pandas as pd
import pyreadstat

SAV = Path(__file__).parent / "CY09_MS_STU_PUF.sav"
OUT_DATA = Path(__file__).parent / "spain_students.parquet"
OUT_LABELS = Path(__file__).parent / "spain_labels.json"

if not SAV.exists():
    raise FileNotFoundError(f"Put {SAV.name} in the same folder as this script")

# read the big file in chunks so it fits in memory, keep only Spain
parts = []
reader = pyreadstat.read_file_in_chunks(pyreadstat.read_sav, str(SAV), chunksize=50_000)
for i, (chunk, meta) in enumerate(reader):
    chunk["CNT"] = chunk["CNT"].astype(str).str.strip()
    parts.append(chunk[chunk["CNT"] == "ESP"])
    print(f"chunk {i + 1}: kept {len(parts[-1])} Spanish students so far in this chunk")

df = pd.concat(parts, ignore_index=True)
df.to_parquet(OUT_DATA, index=False)
print(f"\nSaved {len(df)} Spanish students x {df.shape[1]} columns to {OUT_DATA.name}")

# labels: column meaning + answer codes (e.g. 1 = 'Never', 4 = 'Once a week or more')
_, meta = pyreadstat.read_sav(str(SAV), metadataonly=True)
labels = {
    "column_labels": dict(zip(meta.column_names, meta.column_labels)),
    "value_labels": {col: {str(k): v for k, v in meta.value_labels[name].items()}
                     for col, name in meta.variable_to_label.items()},
}
with open(OUT_LABELS, "w", encoding="utf-8") as f:
    json.dump(labels, f, ensure_ascii=False, indent=1)
print(f"Saved labels for {len(meta.column_names)} columns to {OUT_LABELS.name}")
print(f"Size of {OUT_DATA.name}: {OUT_DATA.stat().st_size / 1e6:.0f} MB")