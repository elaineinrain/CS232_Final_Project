"""
Match each case to its records in the Internet Archive collection of US Supreme Court briefs.

Run:    python build_dataset/match_archive.py
Input:  data/cases_with_facts.csv
Output: data/archive_match.csv

A case matches a record with the same citation and the same docket number or party name. If there
is none, the docket number, a party name and the decision year must all agree.
The list of records is downloaded once and kept in brief_cache.nosync/.
"""
import collections, json, os, re, time
import pandas as pd
import requests

CACHE = "brief_cache.nosync/archive_records.json"
OUT = "data/archive_match.csv"
# words in party names that say nothing about which case it is
GENERIC = set("united states the and inc corp company city state board county commission national department for "
              "commissioner new york labor relations railroad".split())


def download_records():
    """The list of all records in the collection. Downloaded page by page the first time, then read from the saved copy."""
    if not os.path.exists(CACHE):
        records, cursor = [], None
        while True:
            params = {"q": "collection:us-supreme-court", "count": 10000,
                      "fields": "identifier,title,year,subject,description"}
            if cursor:
                params["cursor"] = cursor
            for attempt in range(5):
                try:
                    r = requests.get("https://archive.org/services/search/v1/scrape", params=params, timeout=180)
                    r.raise_for_status()
                    page = r.json()
                    break
                except requests.RequestException as e:
                    print("retry:", type(e).__name__, flush=True)
                    time.sleep(15)
            else:
                raise SystemExit("archive.org is not answering; run this script again later")
            records += page["items"]
            print(len(records), "records", flush=True)
            cursor = page.get("cursor")
            if not cursor:
                break
            time.sleep(2)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with open(CACHE + ".part", "w") as f:
            json.dump(records, f)
        os.replace(CACHE + ".part", CACHE)
    with open(CACHE) as f:
        return [r for r in json.load(f) if r["identifier"].startswith("micro_")]


def words(name):
    """The words of a case name that can identify it."""
    return set(re.findall(r"[a-z]{3,}", str(name).lower())) - GENERIC


def plain_docket(s):
    """Write docket numbers in one standard way, so that '12, Orig.' and '12 Original' are the same."""
    s = str(s).lower().replace("original", "o").replace("orig", "o").replace("misc", "m")
    return re.sub(r"[^0-9a-z]", "", s)


def main():
    """Index the records by citation and by docket number, then look up every case."""
    by_citation, by_docket = collections.defaultdict(list), collections.defaultdict(list)
    for rec in download_records():
        # the title and the description list the same case in several reporters
        listed = str(rec.get("description")).split("Case holding")[0]
        cites = {f"{a} U.S. {b}" for a, b in re.findall(r"\b(\d+) U\. ?S\. (\d+)\b", rec["title"])}
        cites |= {f"{a} U.S. {b}" for a, b in re.findall(r"\b(\d+) U\. ?S\. (\d+)\b", listed)}
        cites |= {f"{a} S. Ct. {b}" for a, b in re.findall(r"\b(\d+) S\. ?Ct\. (\d+)\b", listed)}
        m = re.search(r"\(Nos?\. ([^)]*)\)", rec["title"])
        rec["dockets"] = {plain_docket(x) for x in re.split(r"[,;&]| and ", m[1] if m else "")}
        filed = re.search(r"Opinion filed: (\d{4}-\d\d-\d\d)", str(rec.get("description")))
        rec["decided"] = filed[1] if filed else None
        for c in cites:
            by_citation[c].append(rec)
        for x in re.split(r"[,;&]| and ", m[1] if m else ""):
            by_docket[plain_docket(x)].append(rec)

    rows = []
    for case in pd.read_csv("data/cases_with_facts.csv", low_memory=False).itertuples():
        docket, name, how = plain_docket(case.docket), words(case.name), "citation"
        same_cite = by_citation.get(case.citation, []) if isinstance(case.citation, str) else []
        found = [r for r in same_cite if docket in r["dockets"] or words(r["title"]) & name]
        if not found:
            # second way: docket number, party name and year
            how, year = "docket+name+year", int(str(case.date_decided)[:4])
            found = [r for r in by_docket.get(docket, []) if words(r["title"]) & name and
                     (r["decided"] == case.date_decided or abs(int(r.get("year") or 0) - year) <= 1)]
            found = [r for r in found if r.get("subject") == "Decision"] or found
        if not found:       # a record that shares only the citation is not trusted
            how = "none"
        rows.append({"id": case.id, "term": case.term, "matched_by": how, "records": len(found),
                     "archive_ids": ";".join(r["identifier"] for r in found)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(out["matched_by"].value_counts().to_dict())


if __name__ == "__main__":
    main()
