"""
Add the answers of the Qwen jobs from the HPC to the other predictions, after checking them.

Run:    python run_models/merge_qwen.py old      the 50 pilot cases, facts only and with texts
        python run_models/merge_qwen.py high     the 47 recent cases with texts and the highest reasoning effort
        python run_models/merge_qwen.py short    the 47 recent cases with the highest reasoning effort, facts only and citations by name
Input:  predictions.nosync/from_hpc/qwen_<part>/    <part> is the folder on the HPC: old_1, old_2, high_1, high_2, high_facts or high_names
Output: the files named in JOBS below, in predictions.nosync/, and runs.jsonl

Cases that are already in the output are not added again, so it is safe to run it twice.
"""
import sys
from llm_prompt import load_cases
from run_llm import OUT, append, digest, load

# job: (group of cases, folders on the HPC, [(file name, input version)])
JOBS = {"old": ("pilot", ("old_1", "old_2"), [("qwen_low_facts", "facts"), ("qwen_low_text", "text")]),
        "high": ("recent", ("high_1", "high_2"), [("qwen_high_text", "text")]),
        "short": ("recent", ("high_facts", "high_names"), [("qwen_high_facts", "facts"), ("qwen_high", "names")])}

if len(sys.argv) != 2 or sys.argv[1] not in JOBS:
    raise SystemExit("Use: python run_models/merge_qwen.py old, high or short")
job = sys.argv[1]
group, folders, files = JOBS[job]
parts = [f"{OUT}/from_hpc/qwen_{x}" for x in folders]

# Check every file before anything is written
todo = []
for name, version in files:
    prompts = {c["id"]: digest(c["prompt"]) for c in load_cases(version) if c[group]}
    new, saved = [r for p in parts for r in load(f"{p}/{name}.jsonl")], load(f"{OUT}/{name}.jsonl")
    missing = set(prompts) - {r["id"] for r in new}
    if missing or len(new) != len(prompts):
        raise SystemExit(f"{name}: {len(new)} answers for {len(prompts)} cases, missing: {sorted(missing)}")
    if any(r["input_sha"] != prompts[r["id"]] for r in new):
        raise SystemExit(f"{name}: some answers were made with another input")
    if len({(r["config"], r["model"]) for r in new + saved}) != 1:
        raise SystemExit(f"{name}: the answers were made with different settings or model versions")
    known = {r["id"] for r in saved}
    todo.append((name, [r for r in new if r["id"] not in known]))

# Everything is complete, so add the new answers
for name, rows in todo:
    for r in rows:
        append(f"{OUT}/{name}.jsonl", r)
    print(f"{name}: {len(rows)} answers added")

# Both halves can start in the same second, so the duration is part of the key
key = lambda r: (r["run"], r["started"], r["seconds"])
known = {key(r) for r in load(f"{OUT}/runs.jsonl")}
for r in (r for p in parts for r in load(f"{p}/runs.jsonl")):
    if key(r) not in known:
        append(f"{OUT}/runs.jsonl", r)
