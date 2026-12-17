"""
Collect the text of the precedents and statutes that both sides cite, and add it to the prompts.

Run:    python run_models/fetch_texts.py
Input:  data/llm_inputs.jsonl, data/cases_with_citations_final.csv, data/cases_with_citations_final_llm.csv
Output: data/llm_inputs_text.jsonl      the recent and the pilot cases, with the texts added to the prompt
        data/llm_texts_found.csv        what was found for each citation, and why the others were not
        law_texts.nosync/               downloads, so that a second run does not repeat them

Only the recent cases (decided after the training data of GPT ends) and the 50 pilot cases, only the citations that
both sides share, and only the opinion of the Court: no syllabus, concurrences or dissents. Sources: the Caselaw Access Project,
supremecourt.gov, govinfo.gov (United States Code) and the Legal Information Institute (Constitution).
Statutes have their wording of today, which can differ from the wording at the time of an old case.
Not covered: F.4th, S. Ct. only citations, state laws, and acts cited by name. They stay in the prompt by name.
"""
import collections, html, json, os, re, time
import pandas as pd
import pymupdf, requests
from llm_prompt import INPUTS, JUSTICE, citation

OUT, REPORT, CACHE = "data/llm_inputs_text.jsonl", "data/llm_texts_found.csv", "law_texts.nosync"
# Characters of added text per case, about 180,000 tokens: fits the context window of all three models and stays
# below the size at which GPT-5.6 Luna costs double. If there is more, the longest texts are cut
MOST_TEXT = 750_000
# CAP: our name of a reporter -> its folder in the Caselaw Access Project
COURT = "https://www.supremecourt.gov/opinions/"
CAP = {"U.S.": "us", "F.": "f", "F.2d": "f2d", "F.3d": "f3d", "F. Supp.": "f-supp", "F. Supp. 2d": "f-supp-2d", "F. Supp. 3d": "f-supp-3d",
       "So. 2d": "so2d", "So. 3d": "so3d", "A.2d": "a2d", "A.3d": "a3d", "P.2d": "p2d", "P.3d": "p3d", "N.E.2d": "ne2d", "N.W.2d": "nw2d",
       "S.E.2d": "se2d", "S.W.2d": "sw2d", "S.W.3d": "sw3d"}

session = requests.Session()
session.headers["User-Agent"] = "Mozilla/5.0 (research script)"


def fetch(url, name, delay=0.5):
    """Download once. Returns the path, or None if the page does not exist."""
    path = os.path.join(CACHE, name)
    if os.path.exists(path):
        return path if os.path.getsize(path) else None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(3):
        try:
            r = session.get(url, timeout=180)
            time.sleep(delay)
            if r.status_code == 404:
                open(path, "wb").close()        # remember that it does not exist
                return None
            r.raise_for_status()
            with open(path + ".part", "wb") as f:
                f.write(r.content)
            os.replace(path + ".part", path)
            return path
        except requests.RequestException as e:
            print("   retry:", url, type(e).__name__, flush=True)
            time.sleep(5 * (attempt + 1))
    return None


def words(name):
    """The words of a case name that can identify it."""
    common = {"and", "for", "llc", "ltd", "united", "states", "state", "the", "inc", "corp", "dept", "department", "comm", "board", "commission", "parte", "city", "county", "company", "national", "american"}
    return {w for w in re.findall(r"[a-z]{3,}", name.lower().replace("’", "'")) if w not in common}


def same_name(entry, name):
    """Does the downloaded case have the name that the brief gives? Protects against citations with a wrong number."""
    cited = re.split(r",? \d+ ", entry)[0]
    if " v. " not in cited and not re.match(r"(?i)(?:in re|ex parte)", cited):
        return True         # cited without a name: nothing to compare
    if re.search(r"\b[A-Z]{3,}\b", re.sub(r"\bLLC\b", "", cited if cited != cited.upper() else "")) or re.fullmatch(r"[A-Z]{3,} v\. [A-Z]{3,}", name):
        return True         # short forms such as NFIB v. OSHA cannot be compared
    a, b = words(cited), words(name)
    return not a or not b or any(x[:6] == y[:6] for x in a for y in b)


def tidy(text):
    """Clean the text of an opinion: join broken lines and hide the names of the Justices."""
    text = re.sub(r"\xad\s*\n?", "", text)
    text = re.sub(r"[ \t]+", " ", re.sub(r" *\n", "\n", text))
    text = re.sub(r"(?<![.:;”\"\n])\n(?!\n)", " ", text)      # join the lines of a paragraph
    text = re.sub(r"(?i)\bM[re]s?\.{1,2} (?=(?:Chief )?(?:a )?Justice )", "", JUSTICE.sub("a Justice", re.sub(r"\n{2,}", "\n", text))).strip()
    return re.sub(r"^.{0,60}? delivered the", "A Justice delivered the", text)


# ---- Supreme Court opinions after volume 572, from the PDFs of the Court ----
# HEAD: the line at the top of a page that names the section it belongs to
HEAD = re.compile(r"^(?:Syllabus|Opinion of the Court|Per Curiam|Opinion of .+|Decree|Appendix.*|Judgment.*|Statement of .+|.+,? (?:C\. )?JJ?\.?,? ?(?:,? ?(?:dissenting|concurring)).*)$", re.I)


def pdf_pages(path):
    """For every page: its number, the first page of its case, its section (from the header) and its text."""
    saved = path + ".json"
    if not os.path.exists(saved):
        pages = []
        with pymupdf.open(path) as doc:
            for p in doc:
                lines = [x.strip() for x in p.get_text().split("\n") if x.strip() and "Page Proof Pending" not in x]
                number = start = section = None
                last = -1
                for k, x in enumerate(lines[:6]):
                    m = re.search(r"Cite as:? ?\d+ U\. ?S\. ?_*(\d+)", x)
                    if m:
                        start, last = int(m[1]), k
                    elif re.fullmatch(r"\d{1,4}", x) and number is None:
                        number, last = int(x), k
                    elif HEAD.match(x) and section is None:
                        section, last = x, k
                pages.append([number, start, section, "\n".join(lines[last + 1:])])
        with open(saved, "w", encoding="utf-8") as f:
            json.dump(pages, f)
    with open(saved, encoding="utf-8") as f:
        return json.load(f)


def opinion_of_court(pages):
    """Keep only the opinion of the Court from the pages of a case, without syllabus, concurrences and dissents."""
    main = [p for p in pages if p[2] and re.match(r"(?i)opinion of the court|per curiam", p[2])]
    if not main:        # no majority: the leading opinion comes before the others
        body = [p for p in pages if p[2] and not re.match(r"(?i)syllabus", p[2])]
        for p in body:
            if re.search(r"(?i)dissenting|concurring", p[2]):
                break
            main.append(p)
    if not main:
        return ""
    # The header names one section only, so the first page can begin with the end of the syllabus and the list of
    # lawyers, and the last lines of the opinion can stand on the first page of a concurrence or dissent
    at = pages.index(main[0])
    text = "\n".join(([pages[at - 1][3]] if at else []) + [p[3] for p in main])
    shared = len(pages[at - 1][3]) + 1 if at else 0
    start = re.search(r"(?m)^(?:Per Curiam\.|(?:The )?(?:Chief )?Justice [^\n]{3,40}? (?:delivered|announced) the|[A-Z][\w’']+, (?:C\. )?J\., (?:delivered|announced) the)", text[:shared + 9000])
    text = text[start.start():] if start else text[shared:]
    after = pages.index(main[-1]) + 1
    if after < len(pages) and pages[after][2]:
        other = re.search(r"(?m)^(?:Chief )?Justice [^\n]{3,60}(?:\n[^\n]{0,60}){0,3}?(?:concurring|dissenting)", pages[after][3])
        if other:
            text += "\n" + pages[after][3][:other.start()]
    return tidy(text)


def slip_list():
    """(volume, page) -> (address of the PDF, case name) for the terms whose list shows the citation."""
    found = {}
    for term in range(17, 25):
        path = fetch(f"{COURT}slipopinion/{term}", f"court/list_{term}.html")
        for row in re.findall(r"(?s)<tr>(.*?)</tr>", open(path, encoding="utf-8", errors="replace").read()) if path else []:
            cells = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip() for x in re.findall(r"(?s)<td[^>]*>(.*?)</td>", row)]
            link, cite = re.search(r"href=['\"]([^'\"]+\.pdf)", row), [m for c in cells for m in re.findall(r"^(\d{3}) U\. ?S\. (\d+)$", c)]
            if link and cite and len(cells) > 3:
                found[int(cite[0][0]), int(cite[0][1])] = (link[1], cells[3])
    return found


def court_opinion(volume, page, entry):
    """Find a recent Supreme Court opinion on supremecourt.gov. Returns (text or None, source or reason)."""
    pages, name = None, ""
    if (volume, page) in SLIP:
        link, name = SLIP[volume, page]
        path = fetch("https://www.supremecourt.gov" + link, "court/" + link.split("/")[-1]) if link.startswith("/") else None
        pages = pdf_pages(path) if path else None
        if pages and len(pages) > 250:      # the link leads to a whole volume
            pages = None
    if pages is None:
        for link in VOLUMES.get(volume, []):
            path = fetch(COURT + link, "court/" + link.split("/")[-1])
            every = pdf_pages(path) if path else []
            hits = [k for k, p in enumerate(every) if p[1] == page]
            if not hits:
                continue
            # the odd pages name the case, so the first page is found by counting back
            first = max(0, hits[0] - ((every[hits[0]][0] or page) - page))
            following = next((k for k in range(hits[-1] + 1, len(every)) if every[k][1] and every[k][1] != page), len(every))
            end = next((k for k in range(hits[-1] + 1, following) if following < len(every) and every[k][0] and every[k][0] >= every[following][1]), min(following, hits[-1] + 2))
            pages = every[first:end]
            name = name or " ".join(" ".join(p[3] for p in every[first:first + 2]).split()[:120])
            break
    if not pages:
        return None, "not on supremecourt.gov"
    if name and not same_name(entry, name):
        return None, f"the citation belongs to another case: {name[:60]}"
    text = opinion_of_court(pages)
    return (text, "supremecourt.gov") if len(text) > 500 else (None, "no opinion found in the PDF")


# ---- Older and lower court opinions, from the Caselaw Access Project ----
def cap_opinion(reporter, volume, page, entry):
    """Find an older or lower court opinion in the Caselaw Access Project. Returns (text or None, source or reason)."""
    other = ""
    for n in range(1, 5):       # several short decisions can start on one page
        path = fetch(f"https://static.case.law/{CAP[reporter]}/{volume}/cases/{page:04d}-{n:02d}.json", f"cap/{CAP[reporter]}_{volume}_{page}_{n}.json", 0.2)
        if not path:
            break
        with open(path, encoding="utf-8") as f:
            case = json.load(f)
        if not same_name(entry, case["name"]):
            other = case["name"]
            continue
        opinions = case["casebody"]["opinions"]
        main = [o for o in opinions if o.get("type") in ("majority", "plurality", "unanimous", "lead", "per-curiam")] or opinions[:1]
        text = tidy("\n".join(o["text"] for o in main))
        if len(text) > 500:
            return text, "Caselaw Access Project"
    return None, f"the citation belongs to another case: {other[:60]}" if other else "not in the Caselaw Access Project"


def precedent(entry):
    """Choose the source for one precedent by its reporter and volume."""
    m = re.fullmatch(r"(\d+) (.+) (\d+)", citation(entry))
    if not m:
        return None, "citation not readable"
    volume, reporter, page = int(m[1]), m[2], int(m[3])
    if reporter == "U.S." and volume > 572:
        return court_opinion(volume, page, entry)
    return cap_opinion(reporter, volume, page, entry) if reporter in CAP else (None, f"no free source for {reporter}")


# ---- Statutes ----
def code_section(title, section):
    """Download one section of the United States Code from govinfo.gov."""
    path = fetch(f"https://www.govinfo.gov/link/uscode/{title}/{section}?link-type=html", f"code/{title}_{section}.html", 1)
    if not path:
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        page = f.read()
    m = re.search(r"(?s)<!-- field-start:statute -->(.*?)<!-- field-end:statute -->", page)
    if not m:
        return None
    text = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"(?i)</p>|</h\d>|<br[^>]*>", "\n", m[1])))
    return re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t]+", " ", text)).strip()


def statute(entry):
    """Find the wording of a federal statute or a part of the Constitution. Returns (text or None, source or reason)."""
    m = re.fullmatch(r"(\d+) U\.S\.C\. § ([\w-]+)((?:\(\w+\))*)", entry)
    if m:
        text = code_section(m[1], m[2])
        if not text:
            return None, "not on govinfo.gov"
        part = re.match(r"\((\w+)\)", m[3])
        if part and len(text) > 8000:       # a long section: only the cited subsection, e.g. (e)
            lines, keep, inside = text.split("\n"), [], False
            letter = part[1]
            later = chr(ord(letter) + 1) if re.fullmatch("[a-y]", letter) else None
            for x in lines:
                if x.strip().startswith(f"({letter})") and not keep:
                    inside = True
                elif inside and later and x.strip().startswith(f"({later})"):
                    break
                if inside:
                    keep.append(x)
            if keep:
                text = "\n".join(keep)
        return text, "govinfo.gov"
    m = re.fullmatch(r"U\.S\. Const\. (amend|art)\. ([IVX]+)(?:, § (\d+))?", entry)
    if m:
        first_ten = m[1] == "amend" and m[2] in ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")
        page = "billofrights" if first_ten else ("amendment" if m[1] == "amend" else "article") + m[2].lower()
        path = fetch(f"https://www.law.cornell.edu/constitution/{page}", f"constitution/{page}.html", 10)      # the site asks for 10 seconds
        if not path:
            return None, "not at the Legal Information Institute"
        with open(path, encoding="utf-8", errors="replace") as f:
            t = f.read()
        paragraphs = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", x))).strip() for x in re.findall(r"(?s)<(?:p|h[23])\b[^>]*>.*?</(?:p|h[23])>", t)]
        paragraphs = [x for x in paragraphs if x]
        # the wording starts after the heading, and ends at the first short line that is not "Section 2."
        heading = rf"Amendment {m[2]}\b.*" if m[1] == "amend" else r"Section 1\..*"
        begin = next((k for k, x in enumerate(paragraphs) if re.fullmatch(heading, x)), None)
        if begin is None:
            return None, "wording not found on the page"
        begin += m[1] == "amend"
        end = next((k for k in range(begin, len(paragraphs)) if len(paragraphs[k].split()) < 6 and not paragraphs[k].startswith("Section")), len(paragraphs))
        text = "\n".join(paragraphs[begin:end])
        if m[3]:
            s = re.search(rf"(?s)Section {m[3]}\b.*?(?=\nSection {int(m[3]) + 1}\b|$)", text)
            text = s[0] if s else text
        return text, "Legal Information Institute"
    return None, "state law, or an act cited by name"


def build(case, row, report):
    """Add all texts that were found to the prompt of one case, and note in `report` what happened to each citation."""
    parts = []
    for kind, find in (("precedents", precedent), ("statutes", statute)):
        done = set()
        for entry in json.loads(row[f"{kind}_both_sides"]):
            text, source = find(entry)
            if text and text in done:       # two subsections of a short section
                source, text = source + ", same text as another citation", None
            elif text:
                done.add(text)
                parts.append([kind, entry, text])
            report.append({"id": case["id"], "kind": kind, "citation": entry, "found": "same text" in source or text is not None, "source": source, "characters": len(text or "")})
    total = sum(len(p[2]) for p in parts)
    if total > MOST_TEXT:       # cut the longest texts to one common length
        low, high = 0, max(len(p[2]) for p in parts)
        while high - low > 100:
            middle = (low + high) // 2
            low, high = (middle, high) if sum(min(len(p[2]), middle) for p in parts) <= MOST_TEXT else (low, middle)
        for p in parts:
            if len(p[2]) > low:
                report.append({"id": case["id"], "kind": p[0], "citation": p[1], "found": True, "source": f"CUT to {low} characters", "characters": low})
                p[2] = p[2][:low] + " [The rest of this text is left out.]"
    blocks = []
    for kind, title in (("precedents", "TEXT OF THE PRECEDENTS CITED BY BOTH SIDES"), ("statutes", "TEXT OF THE STATUTES AND CONSTITUTIONAL PROVISIONS CITED BY BOTH SIDES")):
        texts = [f"=== {entry} ===\n{text}" for k, entry, text in parts if k == kind]
        blocks.append(title + "\n" + ("\n\n".join(texts) or "None available."))
    return case["prompt"] + "\n\n" + "\n\n".join(blocks)


def main():
    """Build the prompts with texts for the recent and the pilot cases."""
    global SLIP, VOLUMES
    read = lambda p: pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    llm = read("data/cases_with_citations_final_llm.csv")
    llm.index = read("data/cases_with_citations_final.csv")["id"]
    every = [json.loads(x) for x in open(INPUTS, encoding="utf-8")]
    cases = [c for c in every if c["recent"]] + [c for c in every if c["pilot"] and not c["recent"]]
    # where to find the recent opinions: single PDFs, and PDFs of whole volumes
    SLIP, VOLUMES = slip_list(), collections.defaultdict(list)
    listing = open(fetch(COURT + "USReports.aspx", "court/volumes.html"), encoding="utf-8", errors="replace").read()
    for link in sorted(set(re.findall(r"href=['\"]((?:boundvolumes|preliminaryprint)/(?:\d+)[^'\"]+\.pdf)", listing))):
        if "Ord" not in link:       # orders, not opinions
            VOLUMES[int(re.search(r"/(\d{3})", link)[1])].append(link)
    report, out = [], []
    for n, c in enumerate(cases, 1):
        prompt = build(c, llm.loc[c["id"]], report)
        out.append({**c, "prompt": prompt})
        mine = [r for r in report if r["id"] == c["id"] and not r["source"].startswith("CUT")]
        print(f"{n}/{len(cases)} {c['id']}: {sum(r['found'] for r in mine)} of {len(mine)} texts, {len(prompt):,} characters", flush=True)
    with open(OUT + ".partial", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
    os.replace(OUT + ".partial", OUT)
    table = pd.DataFrame(report)
    table.to_csv(REPORT, index=False, encoding="utf-8-sig")
    whole = table[~table["source"].str.startswith("CUT")]
    print(whole.groupby("kind")["found"].agg(["sum", "count"]).to_string())
    print(f"Saved {OUT}: {len(out)} cases")


if __name__ == "__main__":
    main()
