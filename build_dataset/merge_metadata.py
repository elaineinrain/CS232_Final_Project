"""
Build the two final files: cases with briefs from both sides, with the facts of each case.

Run:    python build_dataset/merge_metadata.py
Input:  data/cases_with_citations.csv, data/cases_clean.csv, data/cases_with_facts.csv
Output: data/cases_with_citations_final.csv      facts, citations and metadata (includes the outcome)
        data/cases_with_citations_final_llm.csv  facts and citations only, with party names in the facts
                                                 replaced and earlier rulings in the same case removed
                                                 from the precedents. It has no id, term or name: its rows are in the
                                                 same order as the other file, so match them by row.
"""
import json, os
import pandas as pd
import mask_names

CITATIONS, METADATA, FACTS = "data/cases_with_citations.csv", "data/cases_clean.csv", "data/cases_with_facts.csv"
OYEZ = "data/oyez_link_check.csv"
FINAL, LLM = "data/cases_with_citations_final.csv", "data/cases_with_citations_final_llm.csv"
# Oyez shows the text of another case (it describes the ruling itself)
BAD_FACTS = ["2005-04-1140"]     # Martin v. Franklin Capital
# The question is missing in the original data; this is the text on Oyez
MISSING_QUESTIONS = {
    "1970-4": "Does an Illinois statute prohibiting the use of intimidation to commit a criminal offense violate freedom of speech?",
    "1981-80-1349": "Did the officer's seizure of the drugs violate Chrisman's \"reasonable expectation of privacy\" guaranteed by the Fourth Amendment?",
}
# term + name, plus id: the 1964 term has two different cases named Cox v. Louisiana
KEYS = ["id", "term", "name"]
COLUMNS = ["docket", "date_decided", "decision_type", "winner", "majority_votes", "minority_votes", "issue_area",
           "issue", "law_type", "law", "question", "normalized_vote_margin"]

# only describe how the data was collected, or identify the case
NOT_FOR_LLM = ["oyez_url", "source", "found_in", "brief_status", "petitioner_table_found", "respondent_table_found"]


def read(path):     # keep every value exactly as it is written, e.g. docket "00-10" and empty cells
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def save(df, path):
    """Write to a temporary file first, so that a stop in the middle cannot damage the old file."""
    df.to_csv(path + ".partial", index=False, encoding="utf-8-sig")
    os.replace(path + ".partial", path)
    print(f"Saved {path}: {len(df)} cases, {len(df.columns)} columns")


# 1. Keep the cases with briefs from both sides, and add the metadata
citations = read(CITATIONS)
citations = citations[(citations["brief_status"] == "both sides") & ~citations["id"].isin(BAD_FACTS)]
cite_columns = [c for c in citations.columns if c not in KEYS]
merged = citations.merge(read(METADATA)[KEYS + COLUMNS], on=KEYS, how="left", validate="one_to_one")
for i, text in MISSING_QUESTIONS.items():
    merged.loc[(merged["id"] == i) & (merged["question"] == ""), "question"] = text
# 2. Add the facts and save the complete version
all_facts = read(FACTS)
merged = merged.merge(all_facts[KEYS + ["facts"]], on=KEYS, how="left", validate="one_to_one")
unmatched = merged.loc[merged["winner"].isna() | merged["facts"].isna() | (merged["facts"] == ""), "id"].tolist()
if unmatched:
    raise SystemExit(f"{len(unmatched)} cases have no metadata or facts, so nothing was saved: {unmatched[:10]}")

save(merged[KEYS + COLUMNS + ["facts"] + cite_columns], FINAL)

# 3. Version for the LLMs: mask the party names in the facts
masker, oyez_names = mask_names.Masker(all_facts["facts"]), read(OYEZ).set_index("id")["page_name"]
merged["facts"] = [masker.mask(f, n, oyez_names.get(i, "")) for f, n, i in zip(merged["facts"], merged["name"], merged["id"])]

# 4. Remove earlier rulings in the same case from the precedents, because their names would identify the case
lists = [c for c in cite_columns if c.endswith("precedents") and c != "n_precedents" or c == "precedents_both_sides"]
masker.count_opponents(merged["precedents"].map(json.loads))
removed = 0
for k, row in merged.iterrows():
    own = set(masker.own_rulings(json.loads(row["precedents"]), row["name"], oyez_names.get(row["id"], ""), int(row["date_decided"][:4])))
    if own:
        removed += len(own)
        for c in lists:
            merged.at[k, c] = json.dumps([p for p in json.loads(row[c]) if p not in own], ensure_ascii=False)
        merged.at[k, "n_precedents"] = str(len(json.loads(merged.at[k, "precedents"])))
print(f"Removed {removed} earlier rulings in the same case from the LLM file")
save(merged[["facts"] + [c for c in cite_columns if c not in NOT_FOR_LLM]], LLM)
