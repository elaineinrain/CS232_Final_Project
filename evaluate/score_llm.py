"""
Compare the predictions with what the Court decided.

Run:    python evaluate/score_llm.py                  the older (pilot) cases and the recent cases
        python evaluate/score_llm.py --out test_run   predictions in another folder
Input:  predictions.nosync/*.jsonl, data/cases_with_citations_final.csv, data/cases_clean.csv, data/llm_inputs.jsonl
Output: predictions.nosync/scores.csv        table 1, also on screen
        predictions.nosync/comparisons.csv   table 2, also on screen

Table 1 has the three dimensions of a prediction for each model, reasoning effort and input version:
  case_outcome        accuracy in percent: share of cases where the predicted winner (petitioner or respondent) is right
  decision_direction  accuracy in percent: share of cases where the predicted direction (liberal or conservative) is right
  vote_margin_error   mean absolute difference between the predicted and the true vote margin, (majority - minority) /
                      (majority + minority), from 0 to 1. Not a percentage: 0 is perfect, lower is better
and, as a check of the first one:
  case_outcome_balanced   mean of the accuracy on cases won by the petitioner and by the respondent, so that always
                      giving the same answer scores 50%. The petitioner wins most cases, which makes accuracy alone look good
The baseline is a guess that ignores the case: always petitioner, conservative, 9-0.
Table 2: did the case outcome accuracy change with more input, with more reasoning, or between older and recent cases?
  The same cases answered under two conditions are compared with the exact McNemar test, different cases with Fisher's exact test.

Cases without a clear winner or direction are left out (two older cases that the Court dismissed).
"""
import argparse, json, os, sys
from math import comb
import pandas as pd

# two scripts in another folder have parts that we need here
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run_models"))
from llm_prompt import INPUTS
from run_llm import OUT, load

MODELS = ("gpt", "gemini", "qwen")
VERSIONS = {"facts": "_facts", "names": "", "text": "_text"}      # input version -> end of the file name
GROUPS = {"older": "pilot", "recent": "recent"}                     # name in the tables -> field in llm_inputs.jsonl


def read_truth():
    """What the Court decided, without the cases that have no clear winner or direction."""
    read = lambda p: pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("id")
    truth = read("data/cases_with_citations_final.csv")
    truth["direction"] = read("data/cases_clean.csv")["scdb_direction"]
    for c in ("majority_votes", "minority_votes", "normalized_vote_margin"):
        truth[c] = truth[c].astype(float)
    return truth[truth["winner"].isin(["petitioner", "respondent"]) & truth["direction"].isin(["liberal", "conservative"])]


def score(a, t):
    """All measures for the answers a and the true outcomes t, two tables with the same cases in the same order."""
    right = a["winner"] == t["winner"]
    # calculated from the predicted votes, so that a slip in the model's own arithmetic does not count
    margin = (a["majority_votes"] - a["minority_votes"]) / (a["majority_votes"] + a["minority_votes"])
    return {"cases": len(t), "case_outcome": 100 * right.mean(),
            "decision_direction": 100 * (a["decision_direction"] == t["direction"]).mean(),
            "vote_margin_error": (margin - t["normalized_vote_margin"]).abs().mean(),
            "case_outcome_balanced": 100 * right.groupby(t["winner"]).mean().mean()}


def mcnemar(better, worse):
    """Two-sided exact test on the cases that only one of the two conditions got right."""
    n = better + worse
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(better, worse) + 1)) / 2 ** n) if n else 1.0


def fisher(a, n, b, m):
    """Two-sided exact test for a of n against b of m."""
    chance = lambda k: comb(n, k) * comb(m, a + b - k) / comb(n + m, a + b)
    return min(1.0, sum(chance(k) for k in range(max(0, a + b - m), min(n, a + b) + 1) if chance(k) <= chance(a) * (1 + 1e-9)))


def main():
    """Score every condition that was run, compare the conditions, and print and save both tables."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=OUT, help="folder with the predictions")
    folder = p.parse_args().out
    truth = read_truth()
    with open(INPUTS, encoding="utf-8") as f:
        inputs = [json.loads(x) for x in f]

    # Table 1: one row for each model, effort and input, and the baseline
    rows, right = [], {}        # right: (group, model, effort, version) -> for each case, whether the outcome is right
    for group, field in GROUPS.items():
        ids = [c["id"] for c in inputs if c[field] and c["id"] in truth.index]
        for model in MODELS:
            for effort in ("low", "high"):
                for version, ending in VERSIONS.items():
                    a = pd.DataFrame(load(f"{folder}/{model}_{effort}{ending}.jsonl"))
                    a = a[a["id"].isin(ids)].set_index("id") if len(a) else a
                    if not len(a):
                        continue        # this condition was not run
                    if len(a) < len(ids):
                        print(f"Note: {model} {effort} {version} has answers for {len(a)} of {len(ids)} {group} cases")
                    t = truth.loc[a.index]
                    rows.append({"group": group, "model": model, "effort": effort, "input": version, **score(a, t),
                                 "reasoning_tokens": a["reasoning_tokens"].mean(), "cost": a["cost"].sum()})
                    right[group, model, effort, version] = a["winner"] == t["winner"]
        if any(r["group"] == group for r in rows):
            guess = pd.DataFrame({"winner": "petitioner", "decision_direction": "conservative", "majority_votes": 9, "minority_votes": 0}, index=ids)
            rows.append({"group": group, "model": "baseline", "effort": "", "input": "", **score(guess, truth.loc[ids])})
    if not rows:
        raise SystemExit(f"No predictions in {folder}. Run run_llm.py first.")

    # Table 2: compare two conditions
    tests = []

    def paired(label, group, model, before, after):
        """Compare two conditions on the same cases. Conditions that were not run are left out."""
        if (group, model, *before) in right and (group, model, *after) in right:
            x, y = right[(group, model, *before)].align(right[(group, model, *after)], join="inner")
            better, worse = int((y & ~x).sum()), int((x & ~y).sum())
            tests.append({"comparison": label, "group": group, "model": model, "before": f"{x.sum()}/{len(x)}", "after": f"{y.sum()}/{len(y)}",
                          "wrong_to_right": better, "right_to_wrong": worse, "p": mcnemar(better, worse)})

    for model in MODELS:
        for group in GROUPS:
            paired("facts -> names", group, model, ("low", "facts"), ("low", "names"))
            paired("names -> text", group, model, ("low", "names"), ("low", "text"))
        paired("facts -> names (high effort)", "recent", model, ("high", "facts"), ("high", "names"))
        paired("names -> text (high effort)", "recent", model, ("high", "names"), ("high", "text"))
        for version in VERSIONS:
            paired(f"low -> high effort ({version})", "recent", model, ("low", version), ("high", version))
        for version in VERSIONS:
            x, y = (right.get((group, model, "low", version)) for group in GROUPS)
            if x is not None and y is not None:
                tests.append({"comparison": f"older -> recent ({version})", "group": "both", "model": model, "before": f"{x.sum()}/{len(x)}",
                              "after": f"{y.sum()}/{len(y)}", "p": fisher(int(x.sum()), len(x), int(y.sum()), len(y))})

    table = pd.DataFrame(rows).round({"case_outcome": 1, "decision_direction": 1, "vote_margin_error": 3, "case_outcome_balanced": 1, "reasoning_tokens": 0, "cost": 2})
    print("\nTable 1. Results (case outcome and decision direction in percent, vote margin error from 0 to 1, cost in dollars)\n" + table.to_string(index=False, na_rep=""))
    table.to_csv(f"{folder}/scores.csv", index=False)
    if tests:
        tests = pd.DataFrame(tests).sort_values("comparison", kind="stable")
        tests["p"] = tests["p"].map(lambda p: "<0.0001" if p < 0.0001 else f"{p:.4f}")
        for c in ("wrong_to_right", "right_to_wrong"):
            if c in tests:
                tests[c] = tests[c].astype("Int64")
        print("\nTable 2. Case outcome accuracy, before and after (not corrected for the number of tests)\n" + tests.to_string(index=False, na_rep=""))
        tests.to_csv(f"{folder}/comparisons.csv", index=False)


if __name__ == "__main__":
    main()
