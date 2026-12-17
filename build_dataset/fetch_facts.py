"""
Download the facts of each case from Oyez.

Test:  python build_dataset/fetch_facts.py          (5 pages; does not write data/cases_with_facts.csv)
Full:  python build_dataset/fetch_facts.py --all    (about 10 hours: Oyez asks for 10 seconds between requests)
"""
import html, json, os, re, sys, time
import pandas as pd
import requests

CACHE = "data/oyez_facts.jsonl"   # progress is saved here, so you can stop and restart
DELAY = 10                        # seconds between requests, set by Oyez's robots.txt
LIMIT = None if "--all" in sys.argv else 5

df = pd.read_csv("data/cases_clean.csv", low_memory=False)
df = df[(df["stage"] == "decided") & (df["term"] <= 2025)].reset_index(drop=True)

def clean(text):
    """Remove the HTML from a text and tidy its spaces."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    return re.sub(r"\s+", " ", text).strip()

# 1. Download each page once. Cases with no question almost never have facts, so skip them.
pages = {}
if os.path.exists(CACHE):
    with open(CACHE) as f:
        pages = {p["oyez_url"]: p for p in map(json.loads, f)}

urls = df.loc[df["question"].notna(), "oyez_url"].unique()
todo = [u for u in urls if u not in pages][:LIMIT]
print(f"{len(pages)} pages already saved, {len(todo)} to fetch")

for i, url in enumerate(todo, 1):
    try:
        r = requests.get(url.replace("www.oyez.org", "api.oyez.org"), timeout=60)
        r.raise_for_status()
        case = r.json()
        c = case.get("citation") or {}
        page = {"oyez_url": url, "oyez_name": case["name"],
                "oyez_citation": f"{c.get('volume')} U.S. {c.get('page')}",
                "facts": clean(case.get("facts_of_the_case"))}
        pages[url] = page
        with open(CACHE, "a") as f:
            f.write(json.dumps(page) + "\n")
    except Exception as e:
        print("Skipped (rerun to retry):", url, e)
    if i % 50 == 0:
        print(f"{i}/{len(todo)}")
    time.sleep(DELAY)

# 2. Add the facts, but only where the page is really about this case
COMMON = {"united", "states", "the", "and", "inc", "corp", "company", "city", "state", "board", "county"}
def words(name):
    """The words of a case name that can identify it."""
    return set(re.findall(r"[a-z]{3,}", name.lower())) - COMMON

def check(row):
    """Is the downloaded page about this case? The citation or a party name must agree."""
    p = pages.get(row["oyez_url"])
    if p is None:
        return "not fetched"
    if p["oyez_citation"] == row["citation"] or words(p["oyez_name"]) & words(row["name"]):
        return "ok"
    return "wrong page"

df["oyez_check"] = df.apply(check, axis=1)
df["facts"] = [pages[u]["facts"] or None if ok == "ok" else None
               for u, ok in zip(df["oyez_url"], df["oyez_check"])]
df.loc[df["oyez_check"] == "wrong page", "question"] = None   # these came from the wrong page too

print(df["oyez_check"].value_counts())
print("Cases with facts:", df["facts"].notna().sum())
missing = [u for u in urls if u not in pages]
if missing:         # never replace the full file with an incomplete one
    print(f"{len(missing)} pages are not downloaded yet, so data/cases_with_facts.csv was not changed")
else:
    df.to_csv("data/cases_with_facts.csv", index=False, encoding="utf-8-sig")
