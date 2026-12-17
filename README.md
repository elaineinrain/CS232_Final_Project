# Can LLMs predict Supreme Court decisions?

CS 232 final project. We give three LLMs the facts of a US Supreme Court case and the precedents and statutes that both sides cited in their merits briefs. Each model predicts three things, and gives a short legal reason:

1. **Case outcome**: whether the petitioner or the respondent wins
2. **Decision direction**: whether the decision is liberal or conservative
3. **Vote margin**: how divided the Court is, calculated from the predicted votes

| | What we compare |
|---|---|
| **Models** | GPT-5.6 Luna (OpenAI API), Gemini 3.6 Flash (Google API), Qwen3.8-27B (open weights, run with vLLM on our HPC) |
| **Input** | `facts`: facts and legal question only. `names`: also the names of the cited precedents and statutes. `text`: also the full text of those cited by both sides |
| **Cases** | 47 **recent** cases, decided after the training data of GPT-5.6 Luna ends (February 16, 2026), and 50 **older** cases, which the models may remember |
| **Reasoning effort** | `low` for everything, and `high` for the recent cases |

All models get the same prompts. Party names and the names of the Justices are hidden, and web search is off.

## Quick start

Needs Python 3.10 on macOS or Linux (on Windows, use WSL). Run everything from the project folder.

```
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**See our results.** This needs no API key, because all predictions are saved in this repository:

```
python evaluate/score_llm.py        # tables with the three dimensions and significance tests
jupyter nbconvert --to notebook --execute --inplace evaluate/analysis.ipynb     # draws the charts again
```

**Try a model** on three cases. This costs less than one cent, takes under a minute and does not touch our saved results:

```
export OPENAI_API_KEY="your key"
python run_models/run_llm.py --model gpt --limit 3 --out test_run
python evaluate/score_llm.py --out test_run
```

For Gemini, set `GEMINI_API_KEY` and use `--model gemini`.

## Folders

| Folder | What is in it |
|---|---|
| `build_dataset/` | Stage 1: scripts that clean the cases and extract the citations |
| `run_models/` | Stage 2: the prompt, and scripts that ask the three models |
| `evaluate/` | Stage 3: scores and charts |
| `data/` | The original data, the finished dataset and the prompts |
| `predictions.nosync/` | All answers of the models, and the score tables |

The ending `.nosync` only tells iCloud not to upload a folder.

## Results

At low effort. Case outcome and decision direction show accuracy. Vote margin shows the mean absolute error (MAE) on a scale from 0 to 1, so lower is better there. The heatmaps and the overall score are in [analysis.ipynb](evaluate/analysis.ipynb).

| | Older: case outcome | Older: decision direction | Older: vote margin MAE | Recent: case outcome | Recent: decision direction | Recent: vote margin MAE |
|---|---|---|---|---|---|---|
| GPT: facts only | 87.5% | 87.5% | 0.122 | 57.4% | 59.6% | 0.222 |
| GPT: facts + citation names | 89.6% | 81.2% | 0.101 | 51.1% | 59.6% | 0.255 |
| GPT: facts + citations full text | 89.6% | 85.4% | 0.132 | 66.0% | 55.3% | 0.279 |
| Gemini: facts only | 87.5% | 79.2% | 0.084 | 61.7% | 61.7% | 0.236 |
| Gemini: facts + citation names | 91.7% | 83.3% | 0.043 | 66.0% | 57.4% | 0.199 |
| Gemini: facts + citations full text | 93.8% | 85.4% | 0.038 | 66.0% | 61.7% | 0.199 |
| Qwen: facts only | 72.9% | 64.6% | 0.304 | 59.6% | 48.9% | 0.270 |
| Qwen: facts + citation names | 62.5% | 66.7% | 0.307 | 59.6% | 44.7% | 0.378 |
| Qwen: facts + citations full text | 62.5% | 62.5% | 0.315 | 55.3% | 51.1% | 0.322 |
| Baseline | 58.3% | 52.1% | 0.494 | 63.8% | 48.9% | 0.369 |

**More reasoning.** We asked the 47 recent cases again at high effort. Each cell shows low → high:

| | Case outcome | Decision direction | Vote margin MAE | Reasoning tokens per case |
|---|---|---|---|---|
| GPT: facts only | 57.4% → 63.8% | 59.6% → 57.4% | 0.222 → 0.303 | 585 → 6,609 |
| GPT: facts + citation names | 51.1% → 59.6% | 59.6% → 48.9% | 0.255 → 0.298 | 504 → 7,588 |
| GPT: facts + citations full text | 66.0% → 57.4% | 55.3% → 59.6% | 0.279 → 0.307 | 391 → 6,173 |
| Gemini: facts only | 61.7% → 66.0% | 61.7% → 57.4% | 0.236 → 0.270 | 26 → 1,591 |
| Gemini: facts + citation names | 66.0% → 70.2% | 57.4% → 70.2% | 0.199 → 0.222 | 83 → 1,989 |
| Gemini: facts + citations full text | 66.0% → 68.1% | 61.7% → 59.6% | 0.199 → 0.251 | 407 → 2,304 |
| Qwen: facts only | 59.6% → 61.7% | 48.9% → 57.4% | 0.270 → 0.326 | 1,861 → 14,870 |
| Qwen: facts + citation names | 59.6% → 61.7% | 44.7% → 48.9% | 0.378 → 0.359 | 2,657 → 16,204 |
| Qwen: facts + citations full text | 55.3% → 59.6% | 51.1% → 51.1% | 0.322 → 0.322 | 3,513 → 11,609 |
| Baseline | 63.8% | 48.9% | 0.369 | |

- GPT and Gemini do much better on older cases than on recent ones. This fits the idea that they remember older cases, but does not prove it.
- For the case outcome of recent cases, no model is clearly better than always answering "petitioner".
- Neither the full texts nor more reasoning changed the case outcome accuracy significantly. With 47 cases, small effects could be missed.
- With more reasoning, case outcome accuracy was higher in eight of the nine comparisons, but only by one to four cases. Vote margin predictions did not improve: on average over the nine comparisons the error was 0.033 higher (95% bootstrap interval 0.004 to 0.061). We made this last check after seeing the results.

## How we evaluate

`score_llm.py` compares each prediction with the real outcome:

| Dimension | Measure | Why we use it |
|---|---|---|
| Case outcome | Accuracy: share of right answers | There are two possible answers, so accuracy is easy to read |
| Decision direction | Accuracy: share of right answers | As above |
| Vote margin | Mean absolute error (MAE) of (majority − minority) / (majority + minority), from 0 to 1 | Tells near misses from big ones. 0 is perfect, lower is better |

The baseline always predicts petitioner, conservative and 9-0. It shows what can be reached without reading the case. The petitioner wins most cases, which makes accuracy alone look good, so the tables also give the balanced accuracy of the case outcome: the mean of the accuracy on petitioner wins and on respondent wins. Always giving the same answer scores only 50% there.

The same cases under two conditions are compared with the exact McNemar test, older with recent cases with Fisher's exact test. Two of the 50 older cases have no clear outcome or direction because the Court dismissed them, so the results use 48.

## What each script does

The scripts run in three stages, and each one saves files that the next one reads. The sections below give the commands.

```
raw cases → facts → briefs → citations → final dataset → prompts → predictions → scores and charts
```

### Stage 1: Build the dataset (`build_dataset/`)

| Script | What it does | How it works |
|---|---|---|
| `data_cleaning.ipynb` | Explores and cleans the original data | Keeps the decided cases with a correct Oyez link, replaces wrong links, drops columns that we do not need, and calculates the true vote margin |
| `fetch_facts.py` | Gets the facts of each case from Oyez | Asks the Oyez API for one page every 10 seconds, as its rules require. Keeps the facts only if the citation or a party name on the page matches our case |
| `match_archive.py` | Finds the briefs of each case in the Internet Archive | Matches by citation together with the docket number or a party name. If that fails, the docket number, a party name and the year must all agree |
| `prefetch_briefs.py` | Downloads the briefs ahead of the next step | Uses several downloads at once, skips files that are already saved, and leaves a site alone if it keeps failing |
| `extract_citations.py` | Extracts the precedents and statutes that each side cites | Works out which side wrote each brief and finds its table of authorities, or reads the whole brief if there is none. Finds the citations with regular expressions, then lists those cited by the petitioner, the respondent and both |
| `case_fixes.py` | Corrects nine cases that the general rules could not read | Each correction was checked by hand. Used by `extract_citations.py`, not run directly |
| `merge_metadata.py` | Creates the two final datasets | Keeps the cases with briefs from both sides and adds facts and metadata. The version for the LLMs has no outcome or case name, and leaves out earlier rulings in the same case |
| `mask_names.py` | Replaces party names with "Petitioner" and "Respondent" | Takes the names from the case title and finds their short forms in the text. Governments and federal agencies stay visible. Some names can be missed. Used by `merge_metadata.py` and `llm_prompt.py`, not run directly |
| `run_all.py` | Runs stage 1 from start to end | Starts the notebook and the scripts above in order, and stops if one fails |

### Stage 2: Ask the models (`run_models/`)

| Script | What it does | How it works |
|---|---|---|
| `llm_prompt.py` | Holds the instructions and the answer format, and writes the prompt of each case | Combines facts, legal question and citations, and hides the names of the Justices. Marks the 47 recent cases by date and picks the 50 older ones evenly by prompt length, without looking at the outcome. Also checks that an answer is valid |
| `fetch_texts.py` | Adds the full text of the precedents and statutes that both sides cite | Downloads them from public legal sources and keeps only the opinion of the Court, without dissents or concurrences. Cuts the longest texts if a prompt would be too long |
| `run_llm.py` | Sends the prompts to GPT, Gemini or Qwen and saves the answers | Sends several requests at once, tries again after errors or invalid answers, and saves each answer when it arrives. Records tokens and cost, and stops at a cost limit. Gives the models no tools, so they cannot search the web |
| `qwen_setup.sh` | Prepares the HPC for Qwen | Installs vLLM and downloads the model. Run once |
| `qwen_hpc.sh` | Runs Qwen on the HPC | A Slurm job that starts a vLLM server on two GPUs and then runs `run_llm.py` against it |
| `merge_qwen.py` | Adds the Qwen answers from the HPC to the other predictions | First checks that no case is missing and that all answers used the same prompts, settings and model version |

### Stage 3: Evaluate (`evaluate/`)

| Script | What it does | How it works |
|---|---|---|
| `score_llm.py` | Compares the predictions with the real outcomes | Calculates the three dimensions for every model, input and effort, adds the baseline, and runs the significance tests |
| `analysis.ipynb` | Draws the charts | Heatmaps of older and recent cases and of low and high effort, and a bar chart of the overall score |

## Run all the experiments

The inputs for the models are already in `data/`. Every answer is saved when it arrives. If a run stops, start the same command again: answered cases are skipped. Because our predictions are saved in `predictions.nosync/`, add `--out my_run` to ask the models again.

**GPT and Gemini** (both API keys set; all of this cost us about $19):

```
for input in facts names text; do
    python run_models/run_llm.py --model gpt gemini --input $input               # older cases
    python run_models/run_llm.py --model gpt gemini --input $input --recent      # recent cases
    python run_models/run_llm.py --model gpt gemini --input $input --recent --effort high
done
```

**Qwen** needs a Slurm cluster with two 48 GB GPUs (we used RTX A6000). Copy `run_llm.py`, `llm_prompt.py`, `qwen_setup.sh` and `qwen_hpc.sh` from `run_models/` into one folder there, without a subfolder. Copy the two files `data/llm_inputs*.jsonl` into a `data/` folder inside it. Then, in that folder:

```
bash qwen_setup.sh             # once: installs vLLM (we used 0.35.0) and downloads the model, 56 GB
sbatch qwen_hpc.sh             # names: all cases; facts: recent cases
sbatch qwen_hpc.sh text        # text: recent cases
sbatch qwen_hpc.sh old 1       # facts and text: older cases, first half
sbatch qwen_hpc.sh old 2       #                              second half
sbatch qwen_hpc.sh high 1      # text with the highest effort: recent cases, first half
sbatch qwen_hpc.sh high 2      #                                             second half
sbatch qwen_hpc.sh high facts  # facts with the highest effort: recent cases
sbatch qwen_hpc.sh high names  # names with the highest effort: recent cases
```

A job stops after 4 hours; submit it again to continue. Copy the results in `predictions.nosync/` back to the same folder here. Copy the files in `old_1/predictions.nosync/` to `predictions.nosync/from_hpc/qwen_old_1/`, and the same for `old_2`, `high_1`, `high_2`, `high_facts` and `high_names`. Then add them to the other predictions:

```
python run_models/merge_qwen.py old
python run_models/merge_qwen.py high
python run_models/merge_qwen.py short
```

Answers can differ a little from ours when the models are asked again, because their output is partly random.

## Build the dataset again (optional)

The finished dataset is already in `data/`. The briefs themselves are not in this repository, because they take up about 2.6 GB and are only needed to extract the citations again. The scripts download them from the Internet Archive and supremecourt.gov into `brief_cache.nosync/`. To build the dataset from the start you need about 3 GB of free space:

```
python build_dataset/run_all.py
```

Keep the computer awake and online: downloading the briefs takes several hours. Every step can be stopped and started again. To run the steps one at a time:

| Step | Command | Creates | Time |
|---|---|---|---|
| 1. Clean the cases | run `build_dataset/data_cleaning.ipynb` | `cases.csv`, `cases_clean.csv` | minutes |
| 2. Get the facts (optional) | `python build_dataset/fetch_facts.py --all` | `cases_with_facts.csv` | about 10 hours |
| 3. Find the archive records | `python build_dataset/match_archive.py` | `archive_match.csv` | minutes |
| 4. Download the briefs | `python build_dataset/prefetch_briefs.py --all` | `brief_cache.nosync/` | several hours |
| 5. Extract the citations | `python build_dataset/extract_citations.py --all` | `cases_with_citations.csv` | under an hour |
| 6. Add facts and metadata | `python build_dataset/merge_metadata.py` | `cases_with_citations_final.csv`, `cases_with_citations_final_llm.csv` | seconds |
| 7. Write the prompts | `python run_models/llm_prompt.py` | `llm_inputs.jsonl` | a minute |
| 8. Add the texts | `python run_models/fetch_texts.py` | `llm_inputs_text.jsonl`, `llm_texts_found.csv` | about half an hour |

`run_all.py` does steps 1 to 6; run 7 and 8 by hand. It skips step 2 because its result is already saved in `data/`. Use `python build_dataset/run_all.py --facts` to include it. `llm_prompt.py` also holds the prompt and the answer format, and `fetch_texts.py` adds the texts for the 97 cases that we use.

If step 5 says that some briefs could not be downloaded, run it again to retry them.

A new build can differ a little from our saved files. When we tested it, seven briefs that we could not download the first time had become available, which gave 2,957 cases instead of 2,950. All other cases had the same citations. The 50 older cases are chosen from the whole list, so a new build can also change which ones are chosen. To repeat our results, use the saved files in `data/`.

## Data files

US Supreme Court cases, 1946–2025.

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
| `cases_with_citations_final_llm.csv` | **Final data for LLMs:** the same cases, with masked facts and without metadata. Its rows are in the same order as `cases_with_citations_final.csv` |
| `llm_inputs.jsonl` | The prompt for each case, with the citations by name. `pilot` marks the 50 older cases, `recent` the 47 recent ones |
| `llm_inputs_text.jsonl` | The prompts of these 97 cases with the texts of the precedents and statutes |
| `llm_texts_found.csv` | Which texts were found, and why the others were not |

Briefs come from the Internet Archive for terms up to 2018 and from supremecourt.gov from 2019. `mask_names.py` replaces the party names for the LLM file. *Martin v. Franklin Capital* (2005-04-1140) is left out because its facts on Oyez belong to another case. `case_fixes.py` holds corrections for nine cases that the general rules could not read.

## Predictions

`predictions.nosync/<model>_<effort><input>.jsonl` has one line per case. The end of the name is `_facts`, `_text`, or nothing for `names`. Each line holds the case `id`, the prediction (`winner` is the case outcome, `decision_direction` the decision direction, and `majority_votes` and `minority_votes` give the vote margin), the justification, the exact model version, tokens, cost and time. `runs.jsonl` holds the settings of every run, including the full system prompt. `scores.csv` and `comparisons.csv` are the tables from `score_llm.py`. `from_hpc/` holds the raw parts from the HPC, which `merge_qwen.py` has already added to these files. `earlier_runs/` holds answers to earlier prompts and old logs; they are not used in the results.

## Limitations

- There are only 47 recent and 48 older cases, and each condition was run once.
- We found no official training cutoff for Gemini and Qwen, so they may have seen some of the recent cases.
- Some cited texts could not be found, or were cut to fit. They stay in the prompt by name. `data/llm_texts_found.csv` lists them. The first ten amendments to the Constitution are among them.
- Statutes have their wording of today, which can differ from the wording at the time of an older case.
- "Low" and "high" effort do not mean the same amount of reasoning in each model. For Qwen, "high" is its level `xhigh`.
