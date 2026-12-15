# CS232_Final_Project

US Supreme Court cases, 1946–2025, with the facts of each case and the precedents and statutes that both sides cited in their merits briefs.

**Final data**, one row per case with briefs from both sides:

- `data/cases_with_citations_final.csv`: facts, citations and case metadata, including the outcome
- `data/cases_with_citations_final_llm.csv`: facts and citations only, for LLMs. Party names in the facts are replaced with "Petitioner" and "Respondent", and earlier rulings in the same case are removed from the precedents. It has no `id`, `term` or `name`. Its rows are in the same order as `cases_with_citations_final.csv`, so match answers to cases by row number.

## Set up

Needs Python 3.10 and about 3 GB of free space.

```
python3.10 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```
python run_all.py
```

Run it from the project folder. Keep the computer awake and online: downloading the briefs takes several hours. Every step can be stopped and started again. To run the steps one at a time:

| Step | Command | Creates | Time |
|---|---|---|---|
| 1. Clean the cases | run `data/data_cleaning.ipynb` | `cases.csv`, `cases_clean.csv` | minutes |
| 2. Get the facts (optional) | `python fetch_facts.py --all` | `cases_with_facts.csv` | about 10 hours |
| 3. Find the archive records | `python match_archive.py` | `archive_match.csv` | minutes |
| 4. Download the briefs | `python prefetch_briefs.py --all` | `brief_cache.nosync/` | several hours |
| 5. Extract the citations | `python extract_citations.py --all` | `cases_with_citations.csv` | under an hour |
| 6. Add facts and metadata | `python merge_metadata.py` | `cases_with_citations_final.csv`, `cases_with_citations_final_llm.csv` | seconds |

`run_all.py` skips step 2 because its result is already saved in `data/`. Use `python run_all.py --facts` to include it.

If step 5 says that some briefs could not be downloaded, run it again to retry them.

## Data files

| File in `data/` | What it is |
|---|---|
| `cases.parquet` | Original data, from [chrissoria/supreme-court-cases](https://huggingface.co/datasets/chrissoria/supreme-court-cases) |
| `oyez_link_check.csv` | Which Oyez links are correct. Partly checked by hand, so no script creates it: do not delete |
| `cases.csv` | The original data as CSV |
| `cases_clean.csv` | Decided cases with a correct Oyez link |
| `cases_with_facts.csv` | The same cases, with facts where Oyez has them |
| `archive_match.csv` | Internet Archive records for each case |
| `cases_with_citations.csv` | Citations for every case with facts and a place to look for briefs |
| `cases_with_citations_final.csv` | **Final data:** only the cases with briefs from both sides, with facts and metadata |
| `cases_with_citations_final_llm.csv` | **Final data for LLMs:** the same cases, with masked facts and without metadata |

Briefs come from the Internet Archive for terms up to 2018 and from supremecourt.gov from 2019. `mask_names.py` replaces the party names for the LLM file. *Martin v. Franklin Capital* (2005-04-1140) is left out because its facts on Oyez belong to another case. `case_fixes.py` holds corrections for nine cases that the general rules could not read.
