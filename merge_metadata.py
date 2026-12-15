"""
Add case metadata to the final citations file.

Run:    python merge_metadata.py      (safe to run again: the columns are replaced, not repeated)
Input:  data/cases_clean.csv, data/cases_with_citations_both_sides.csv
Output: data/cases_with_citations_both_sides.csv
"""
import os
import pandas as pd

METADATA = "data/cases_clean.csv"
CITATIONS = "data/cases_with_citations_both_sides.csv"
# term + name, plus id: the 1964 term has two different cases named Cox v. Louisiana
KEYS = ["term", "name", "id"]
COLUMNS = ["docket", "date_decided", "decision_type", "winner", "majority_votes", "minority_votes", "issue_area",
           "issue", "law_type", "law", "question", "normalized_vote_margin"]


def read(path):     # keep every value exactly as it is written, e.g. docket "00-10" and empty cells
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


citations = read(CITATIONS).drop(columns=COLUMNS, errors="ignore")
metadata = read(METADATA)[KEYS + COLUMNS]

merged = citations.merge(metadata, on=KEYS, how="left", validate="one_to_one", indicator=True)
unmatched = merged.loc[merged["_merge"] != "both", "id"].tolist()
if unmatched:
    raise SystemExit(f"{len(unmatched)} cases have no metadata, so nothing was saved: {unmatched[:10]}")

# order: id, term, name, metadata, then the citation columns
rest = [c for c in citations.columns if c not in KEYS]
merged = merged[["id", "term", "name"] + COLUMNS + rest]
merged.to_csv(CITATIONS + ".partial", index=False, encoding="utf-8-sig")
os.replace(CITATIONS + ".partial", CITATIONS)

print(f"Saved {CITATIONS}: {len(merged)} cases, {len(merged.columns)} columns")
print("Empty values:", {c: int((merged[c] == "").sum()) for c in COLUMNS if (merged[c] == "").any()})
