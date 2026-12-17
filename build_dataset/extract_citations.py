"""
Build `precedents` and `statutes` columns from both sides' merits briefs.

  Terms up to 2018: Internet Archive, US Supreme Court Records and Briefs
  Terms 2019-2025:  supremecourt.gov docket pages

Pilot:  python build_dataset/extract_citations.py            (200 cases)
Full:   python build_dataset/extract_citations.py --all      (every case that has facts)
Run "python build_dataset/prefetch_briefs.py --all" first: it downloads the same briefs much faster.

Downloads are kept in brief_cache.nosync/, so an interrupted run can be restarted.
The output file is replaced only when a run finishes. Then run merge_metadata.py for the final files.
"""
import datetime, difflib, html, json, os, re, sys, time, urllib.parse
import pandas as pd
import requests
import case_fixes

CASES, MATCHES = "data/cases_with_facts.csv", "data/archive_match.csv"
CACHE = "brief_cache.nosync"
RUN_ALL = "--all" in sys.argv
OUT = "data/cases_with_citations.csv" if RUN_ALL else "data/pilot_citations.csv"
PILOT_ARCHIVE, PILOT_COURT, SEED = 150, 50, 232
DELAY = 1.5   # seconds between downloads
session = requests.Session()
GAVE_UP = []


# ---------- downloading ----------
def fetch(url, path, binary=False):
    """Download once, then reuse the saved copy. Returns None if it is unavailable."""
    path = os.path.join(CACHE, path)
    if not os.path.exists(path):
        for attempt in range(3):
            try:
                r = session.get(url, timeout=120)
                time.sleep(DELAY)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(r.content)
                break
            except requests.RequestException as e:
                print("   retry:", url[-70:], type(e).__name__, flush=True)
                time.sleep(8 * (attempt + 1))
        else:
            print("   GAVE UP:", url, flush=True)     # run the script again to retry these
            GAVE_UP.append(url)
            return None
    if binary:
        return path
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def archive_index():
    """Titles and citations of every archive record: used to check and name citations."""
    path = os.path.join(CACHE, "archive_index.json")
    if not os.path.exists(path):
        items, cursor = [], None
        while True:
            params = {"q": "collection:us-supreme-court", "count": 10000,
                      "fields": "identifier,title,subject,description"}
            if cursor:
                params["cursor"] = cursor
            r = session.get("https://archive.org/services/search/v1/scrape", params=params, timeout=180)
            r.raise_for_status()
            page = r.json()
            items += page["items"]
            cursor = page.get("cursor")
            if not cursor:
                break
            time.sleep(DELAY)
        with open(path, "w") as f:
            json.dump(items, f)
    with open(path) as f:
        return json.load(f)


# ---------- known Supreme Court decisions ----------
# US: "410 U.S. 113". KNOWN: citation -> (name, year). SCT_TO_US: "93 S. Ct. 705" -> the same case in U.S. Reports.
# BY_VOLUME and BY_PAGE: the known citations with that volume or page number
US = r"(\d{1,3})\s+U\.?\s?S\.?,?\s+(\d{1,4})"
KNOWN, SCT_TO_US, BY_VOLUME, BY_PAGE = {}, {}, {}, {}


def load_known():
    """Fill KNOWN with the name and year of every known decision, from the archive titles and from our own case list."""
    for item in archive_index():
        if item.get("subject") != "Decision" or not item["identifier"].startswith("micro_"):
            continue
        listed = str(item.get("description")).split("Case holding")[0]
        m = re.match(r"(.+?), " + US + r" \((\d{4})\)", item["title"])
        if not m:
            continue
        cite = f"{int(m[2])} U.S. {int(m[3])}"
        KNOWN.setdefault(cite, (m[1], int(m[4])))
        for a, b in re.findall(r"(\d+) S\. ?Ct\. (\d+)", listed):
            SCT_TO_US.setdefault(f"{a} S. Ct. {b}", cite)
    everything = pd.read_csv("data/cases.csv", low_memory=False)
    for r in everything.itertuples():
        if isinstance(r.citation, str) and re.fullmatch(US, r.citation):
            KNOWN.setdefault(r.citation, (r.name, int(str(r.date_decided)[:4])))
    for k in KNOWN:
        vol, pg = k.split(" U.S. ")
        BY_VOLUME.setdefault(vol, []).append(k)
        BY_PAGE.setdefault(pg, []).append(k)


# ---------- finding the merits briefs ----------
# Words in a title that show what a document is. The odd spellings are scanning errors that really occur.
# PET and RES: the side of the petitioner or respondent. "Appellant" and "appellee" are the older names
NOT_MERITS = re.compile(r"amic|opposition|oppos|reply|certiorari|petition\b|jurisdiction|motion|rehear|appendix|docket|"
                        r"opinion|per curiam|transcript|record|memorand|index|letter|stay|affirm|dismiss|key to", re.I)
PET = re.compile(r"petit\w{0,3}ner|petitions brief|appell?ant|appellent|plaintiff|applicant", re.I)
RES = re.compile(r"respond[ea]?n[de]?[et]t?|appell?ee|appelles|defendant", re.I)
SUPPORTS_PET = re.compile(r"(?:in\s+support\s+of|supporting)\s+(?:the\s+)?(?:petitioner|appellant|reversal|vacatur)", re.I)


def side_from_title(title, case_name):
    """'P', 'R' or None for an archive document title."""
    title = re.sub(r"^\W*\d+\W*", "", title).replace("'", "").replace("’", "")
    title = re.sub(r"(?i)\b(?:breif|biref)", "brief", title)
    if NOT_MERITS.search(title) or not re.search(r"brief", title, re.I):
        return None
    p, r = PET.search(title), RES.search(title)
    if bool(p) != bool(r):
        return "P" if p else "R"
    if p and r:
        return None
    # e.g. "Brief for the United States": use the party's position in the case name
    parts = re.split(r"\sv\.?\s", case_name, maxsplit=1)
    who = re.sub(r"(?i)^.*?brief\s+(?:for|of|fo|on behalf of)\s+(?:the\s+)?(?:(?:commonwealth|state) of\s+)?", "", title).strip().lower()
    who = {"nlrb": "national labor relations board"}.get(who, who)
    if len(parts) == 2 and len(who) > 4:
        hits = [who[:14] in part.lower() for part in parts]
        if hits[0] != hits[1]:
            return "P" if hits[0] else "R"
    return None


# TITLE: the line of a document that says what it is, e.g. "BRIEF FOR THE PETITIONER".
# TABLE_HEAD: the heading "Table of Authorities"
TITLE = re.compile(r"(?im)^[^\w\n]{0,6}((?:(?:joint|opening|merits|supplemental)\s+)?(?:reply\s+)?brief\s+(?:for|of|on\s+behalf\s+of|amic|in)\b[^\n]{0,90}"
                   r"|(?:reply|amic\w+\s+curiae)\s+brief\b[^\n]{0,60}|motion\s+for\s+leave[^\n]{0,60}|petition\s+for\s+(?:a\s+)?writ[^\n]{0,40}"
                   r"|jurisdictional\s+statement[^\n]{0,10}|(?:joint\s+)?appendix)[^\n]{0,10}$")
TABLE_HEAD = re.compile(r"(?im)^[^\w\n]{0,6}table\s+of\s+(?:cited\s+)?(?:authorities|cases|citations)(?!.*(?:cont|\.\s?\.|\d))[^\n]{0,12}$")


def document_side(text, case_name, nearest_end=False):
    """Read a document's own title: 'P', 'R', 'other' (not a merits brief) or None (no readable title)."""
    titles = [m for m in TITLE.finditer(text) if m[1][0].isupper() and not re.search(r"\.{3,}|(?:\. ){3,}", m[0])]
    if nearest_end:
        titles = [m for m in reversed(titles) if "brief" in m[1].lower()]
    titles = [m for m in titles if not re.search(r"\sv[.s]\s", text[m.start():m.end() + 60])]   # a brief cited in another brief
    for m in titles[:1]:
        following = re.sub(r"\s+", " ", text[m.end():m.end() + 110])
        if NOT_MERITS.search(m[1]) or re.search(r"amic|in opposition", following, re.I):
            return "other"
        return side_from_title(re.sub(r"\s+", " ", m[1]), case_name)
    return None


# AS_AMICUS: a brief of someone who is not a party. OPINION: where the Court's own decision begins
AS_AMICUS = re.compile(r"brief\s+(?:for|of)\b[^.]{0,200}?\bas\s+amic|interests?\s+of\s+(?:the\s+)?amic", re.I)
OPINION = re.compile(r"J\.?,\s+delivered\s+the\s+opinion\s+of\s+the\s+Court,?\s+in\s+which|^\W*Syllabus\W*$|"
                     r"syllabus\s+constitutes\s+no\s+part\s+of\s+the\s+opinion", re.M)


def drop_opinion(text):
    """A few scans have the Court's own decision attached after the brief. Cut it off: it would leak the outcome."""
    m = OPINION.search(text, 5000)
    return text[:max(5000, m.start() - 4000)] if m else text


def split_combined(text, case_name):
    """Some records are a single file. Cut it at each Table of Authorities and keep the merits briefs."""
    heads = [m.start() for m in TABLE_HEAD.finditer(text)]
    found = {"P": [], "R": []}
    for i, start in enumerate(heads):
        end = heads[i + 1] if i + 1 < len(heads) else len(text)
        table = find_table(text[start - 5:start + 45000])
        after = start + (len(table) if table else 1500)
        side = document_side(text[after - 300:min(after + 4000, end)], case_name)     # the title is repeated after the table
        if side is None:
            side = document_side(text[max(0, start - 8000):start], case_name, nearest_end=True)
        if side in found and table and not AS_AMICUS.search(text[after - 300:after + 1500]):
            found[side].append(drop_opinion(text[max(0, start - 5):end]))
    return found


def archive_briefs(case, ids):
    """Download both sides' merits briefs of one case from the Internet Archive. Returns ({'P': [texts], 'R': [texts]}, how they were found)."""
    briefs, how = {"P": [], "R": []}, "named files"
    combined = []
    for rec in ids:
        meta = fetch(f"https://archive.org/metadata/{rec}", f"meta/{rec}.json")
        if not meta:
            continue
        names = [f["name"] for f in json.loads(meta).get("files", []) if f["name"].endswith("_djvu.txt")]
        separate = [n for n in names if n != f"{rec}_djvu.txt"]
        if not separate and names:
            combined.append((rec, names[0]))
        for n in separate:
            side = side_from_title(n[len(rec):-len("_djvu.txt")], case.name)
            if side:
                safe = re.sub(r"[^\w.-]", "_", n)
                text = fetch(f"https://archive.org/download/{rec}/{urllib.parse.quote(n)}", f"archive/{safe}")
                if text and not AS_AMICUS.search(text[:3000]):      # trust the brief's own cover over the file label
                    cover = document_side(text[:5000], case.name)
                    briefs[cover if cover in briefs else side].append(drop_opinion(text))
    if not (briefs["P"] and briefs["R"]) and combined:
        how = "combined file"
        for rec, n in combined:
            text = fetch(f"https://archive.org/download/{rec}/{urllib.parse.quote(n)}", f"archive/{rec}.txt")
            if text:
                for side, parts in split_combined(text, case.name).items():
                    briefs[side] += parts
    return briefs, how


# Docket entries that show that the Court took the case
GRANTED = re.compile(r"petitions? granted|certiorari[^.]{0,60}granted|probable jurisdiction|treated as a petition|"
                     r"question of jurisdiction|set for (?:oral )?argument", re.I)


def party_side(text, case_name):
    """Which side a brief belongs to, judged by the party names in the case title."""
    common = {"united", "states", "state", "board", "company", "department", "commission", "national", "county", "federal"}
    parts = [set(re.findall(r"[a-z]{4,}", p.lower())) - common for p in re.split(r"\sv\.?\s", case_name, maxsplit=1)]
    said = set(re.findall(r"[a-z]{4,}", text.lower()))
    hits = [bool(p & said) for p in parts]
    return "PR"[hits.index(True)] if len(hits) == 2 and hits[0] != hits[1] else None


def docket_entries(docket):
    """Read a docket page of supremecourt.gov: a list of (date, text of the entry, [(address, label) of its PDFs])."""
    page = fetch(f"https://www.supremecourt.gov/docket/docketfiles/html/public/{docket.lower()}.html", f"docket/{docket}.html")
    entries = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", page or "", re.S):
        text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", row))).strip()
        links = [(html.unescape(u), re.sub(r"<[^>]+>", "", t).strip()) for u, t in
                 re.findall(r"<a\s+[^>]*?href\s*=\s*[\"']?\s*(http[^\"'>]+?\.pdf)[^>]*>(.*?)</a>", row, re.S | re.I)]
        m = re.match(r"(\w{3} \d\d \d{4}) (.*)", text)
        if m:
            entries.append((datetime.datetime.strptime(m[1], "%b %d %Y"), m[2], links))
    return entries


def court_briefs(case):
    """The same as archive_briefs, but from the docket pages of supremecourt.gov. Only briefs filed after the Court took the case count."""
    import pymupdf
    briefs, how = {"P": [], "R": []}, "docket page"
    main_docket = str(case.docket)

    def collect(docket, by_name_only):
        entries = docket_entries(docket)
        granted = [d for d, t, _ in entries if GRANTED.search(t)]
        for date, text, links in entries:
            if not granted or date < min(granted) or not text.startswith("Brief"):
                continue
            if re.search(r"amic|in opposition|not accepted|electronically", text[:250], re.I):
                continue
            label = text.split(" filed")[0][:150]
            p, r = PET.search(label[:70]), RES.search(label[:70])
            side = party_side(label, case.name)
            if not by_name_only and (p or r):
                side = "P" if p and (not r or p.start() < r.start()) else "R"
            if side and SUPPORTS_PET.search(label):
                side = "P"
            main = [u for u, t in links if "main" in t.lower()] or [u for u, _ in links][:1]
            if not main or not side or (by_name_only and side in had):
                continue
            pdf = fetch(main[0], "pdf/" + re.sub(r"[^\w.-]", "_", urllib.parse.unquote("_".join(main[0].split("/")[-3:]))), binary=True)
            if pdf:
                try:
                    with pymupdf.open(pdf) as doc:
                        briefs[side].append("\f".join(pg.get_text() for pg in doc))
                except Exception as e:
                    print("   unreadable PDF:", pdf, e)
        return entries

    had = set()
    entries = collect(main_docket, False)
    if not (briefs["P"] and briefs["R"]):      # consolidated cases: briefs may sit on the other docket
        had = {k for k in briefs if briefs[k]}
        text = " ".join(t for _, t, _ in entries if re.search("consolidated", t, re.I))
        for other in sorted(set(re.findall(r"\b\d\d-\d{1,4}\b", text)) - {main_docket})[:3]:
            collect(other, True)
            how = "docket page (linked cases)"
    return briefs, how


# ---------- reading the citations ----------
# HEADING: start of the Table of Authorities. BODY: headings that come after it, so the table ends there
HEADING = re.compile(r"(?im)^.{0,25}(?:(?:table|index)\s+(?:of|to)\s+(?:cited\s+)?(?:authorities|cases|citations)|"
                     r"(?:authorities|cases|citations)\s+cited|citations?|authorities|cases)\b.{0,14}$")
BODY = re.compile(r"(?im)^.{0,8}(?:opinions?\s+below|jurisdiction|in\s+the\s+supreme\s+court|statement\s+of\s+the\s+case|"
                  r"questions?\s+presented|brief\s+(?:for|of|on)|preliminary\s+statement|introduction|statement|summary of)\b[^\n]{0,60}$")
# REPORTER: the books that court decisions are published in. CITE: volume, reporter, page, e.g. "410 U.S. 113"
REPORTER = (r"U\.?\s?S\.?|S\.\s?Ct\.|L\.\s?Ed\.(?:\s?2d)?|F\.?\s?(?:2d|3d|4th)|F\.?\s?Supp\.?(?:\s?[23]d)?|F\.|"
            r"(?:N\.\s?E\.|N\.\s?W\.|S\.\s?E\.|S\.\s?W\.|P\.|A\.|So\.)(?:\s?[23]d)?|N\.\s?Y\.\s?S\.(?:\s?2d)?|Cal\.\s?Rptr\.(?:\s?[23]d)?")
CITE = re.compile(rf"(?<![\w.])(\d{{1,4}})\s+({REPORTER}),?\s+(?:[(\[]\d{{1,2}}\s+[A-Z][A-Za-z.]{{2,8}}[)\]]\s+)?(\d{{1,4}})(?![\d]|\s?d\b|\s*U\.?\s?S\.?\s?C|\s*Stat)")
# USC: a federal statute, e.g. "42 U.S.C. § 1983(a)". USC_HEAD: only the title, as a heading in the table.
# SECTION: a line with only the section, which belongs to the heading above it
USC = re.compile(r"\b(\d{1,2})\s+U\.?\s?S\.?\s?C\.?(?:\s?A\.?|\s?S\.)?,?\s*(?:\((?:Supp|19|20)[^)]{0,20}\)\s*)?"
                 r"(?:§+|\$+|Sec(?:tions?|s)?\.?|Sections?)?\s*(\d{1,5}[a-z]{0,3}(?:-\d+[a-z]?)?)((?:\s?\(\w{1,4}\))*)")
USC_HEAD = re.compile(r"\b(\d{1,2})\s+U\.?\s?S\.?\s?C\.?(?:\s?A\.?)?[\s:.,—-]*$")
SECTION = re.compile(r"^\s*(?:§+|\$|Sec(?:tion|\.)?)\s*(\d{1,5}[a-z]{0,3}(?:-\d+[a-z]?)?)((?:\s?\(\w{1,4}\))*)")
# The Constitution: "Fourth Amendment", "Amend. IV", "Art. III, § 2"
ORDINALS = dict(zip("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth "
                    "sixteenth seventeenth eighteenth nineteenth".split(),
                    "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX".split()))
ROMAN = set(ORDINALS.values()) | {"XX", "XXI", "XXII", "XXIV", "XXV", "XXVI"}
AMEND = re.compile(rf"\b({'|'.join(ORDINALS)})\s+amendment|\bamend(?:ment|\.)?s?,?\s+([IVX]+)\b", re.I)
SECTIONS_IN = {"I": 10, "II": 4, "III": 3, "IV": 4}      # how many sections each article has
ARTICLE = re.compile(r"(U\.?\s?S\.?\s+Const[^\n]{0,30}?|United States Const[^\n]{0,30}?|^\s*)art(?:icle|\.)\s+([IVX]+)\b(?:,?\s*(?:§+|\$|sec(?:tion|\.)?)\s*(\d{1,2}))?", re.I | re.M)
# Acts cited by name, e.g. "Clean Air Act of 1970", and the codes of the states
ACT = re.compile(r"\b((?:[A-Z][\w'’&-]+,?\s+(?:(?:of|and|the|for|in|to)\s+){0,2}){1,9}Act)\b(\s+of\s+(?:\w+\s+\d{1,2},\s+)?(?:18|19|20)\d\d)?")
STATE_CODE = re.compile(r"\b(C\.\s?R\.\s?S\.|O\.C\.G\.A\.|A\.R\.S\.|K\.S\.A\.|N\.J\.S\.(?:\s?A\.)?|M\.C\.L\.A?\.?|R\.C\.W?\.?|RSMo\.?|"
                        r"(?:[A-Z][a-z]+\s){1,5}(?:Law|Code)(?=\s?§)|(?:[A-Z][A-Za-z]*\.\s?){1,3}(?:[A-Z][a-z]+\.?\s){0,4}(?:Code|Stat\.|Laws|Law)(?:\s?(?:Ann|Tit)\.?)?(?!\s?Regs?))[^\n§\d]{0,12}§+\s*([\d.:-]*\d)")


def find_table(text):
    """The Table of Authorities: the heading followed by the most citations."""
    best, best_n = "", 2
    for m in HEADING.finditer(text[:max(60000, len(text) // 3)]):
        seg = text[m.end():m.end() + 40000]
        ends = [e for e in BODY.finditer(seg) if e.start() > 500 and not re.search(r"\.{3,}|(?:\. ){3,}|\s[\divx]+\s*$", e[0])]
        for e in ends:      # the body starts where citations with page numbers stop
            after = seg[e.start():e.start() + 1500]
            if len(re.findall(r"(?m)(?:\.{3,}|(?:\. ){3,}).{0,12}\d+\s*$|passim", after)) < 3:
                seg = seg[:e.start()]
                break
        else:
            seg = seg[:12000]
        n = len(CITE.findall(seg)) + len(USC.findall(seg))
        if n > best_n:
            best, best_n = seg, n
    return best


def tidy(s):
    """Replace every run of spaces and line breaks with one space."""
    return re.sub(r"\s+", " ", s).strip()


def clean_name(raw):
    """Case name printed just before a citation in the table."""
    # dotted lines and page numbers stand between two entries: mark them with ¶ and keep what follows
    s = re.sub(r"(?:[.·…_-]\s?){3,}", " ¶ ", raw)
    s = re.sub(r"¶(?:[\s\d,.;*–-]|\b(?:[ivxl]+|[IVXL]+)\b(?!\.)|passim)*", "¶", s)
    s = tidy(s.split("¶")[-1])
    s = re.sub(r"^(?:.*\b(?:page|cases|continued|passim)\b\W*)", "", s, flags=re.I)
    s = re.sub(r"(?i)\s+v[.,]*\s+", " v. ", s)
    versus = r"\sv\.\s|\bIn re\b|\bEx parte\b|\bMatter of\b"
    for m in reversed(list(re.finditer(r"\)?[\s\d,_]*\b\d{1,3}[\s_]+(?=[A-Z])|\)\s+(?=[A-Z])", s))):
        if re.search(versus, s[m.end():]):      # drop the tail of the previous entry
            s = s[m.end():]
            break
    s = re.sub(r"^[\W\d]+", "", s).strip(" ,;:")
    # a name that looks damaged by the scan is left out
    ok = re.search(versus, s) and s.count(" v. ") <= 1 and s[:1].isupper() and 6 < len(s) < 120
    junk = re.search(r"\b[b-df-hj-np-tv-xz]{5,}\b|[a-z]{19,}|[^\w\s.,'’&()/:;-]|Error|\b(\w)\1\1", s)
    return s if ok and not junk else ""


def reporter(r):
    """Write the name of a reporter in one standard way, e.g. 'U. S.' -> 'U.S.' and 'F. 2d' -> 'F.2d'."""
    r = re.sub(r"\s", "", r)
    if re.fullmatch(r"U\.?S\.?", r):
        return "U.S."
    if r.startswith("S.Ct"):
        return "S. Ct."
    if re.match(r"F\.?Supp", r):
        return ("F. Supp. " + re.sub(r".*Supp\.?", "", r)).strip()
    m = re.match(r"F\.?(2d|3d|4th)", r)
    return f"F.{m[1]}" if m else re.sub(r"\.(?=[23]d)", ". ", r) if not r.startswith(("N.", "S.", "P.", "A.")) else r


def repair(cite, name):
    """Fix one misread number when the name and the other number match a known decision."""
    vol, pg = cite.split(" U.S. ")
    for k in BY_VOLUME.get(vol, []) + BY_PAGE.get(pg, []):
        if difflib.SequenceMatcher(None, name.lower(), KNOWN[k][0].lower()).ratio() > 0.85:
            return k
    return cite


def read_precedents(text, case):
    """{citation: display name}. Later decisions and the case itself are never included."""
    own = re.fullmatch(US, str(case.citation))
    own_vol, decided = int(own[1]) if own else 999, int(str(case.date_decided)[:4])
    out, last_end, entry_has_cite = {}, 0, False
    for m in CITE.finditer(text):
        gap = text[last_end:m.start()]
        before, previous_end = text[max(0, m.start() - 40):m.start()], last_end
        last_end = m.end()
        # skip the earlier history of a case, e.g. "cert. denied, 410 U.S. 113"
        if re.search(r"(?:denied|dismissed|granted|aff.?d|rev.?d|vacated|affirmed|reversed)[^A-Za-z]{0,12}$|(?:sub nom|see also)", before, re.I):
            continue
        # the same case in another reporter, printed right after the first citation: count it once
        parallel = previous_end and len(gap) < 14 and not re.search(r"[A-Za-z]{2,}", gap)
        rep = reporter(m[2])
        cite = f"{int(m[1])} {rep} {int(m[3])}"
        cite = SCT_TO_US.get(cite, cite)
        if rep.startswith("L.") or (parallel and " U.S. " not in cite):
            continue
        if " U.S. " in cite:
            if cite not in KNOWN and clean_name(gap):
                cite = repair(cite, clean_name(gap))
            vol, pg = int(cite.split()[0]), int(cite.split()[-1])
            # a later volume or the case itself would give away the decision
            if vol == 0 or pg == 0 or vol > own_vol or (own and cite == case.citation):
                continue
            if cite in KNOWN:
                if KNOWN[cite][1] > decided:
                    continue
                out[cite] = f"{KNOWN[cite][0]}, {cite} ({KNOWN[cite][1]})"
                continue
            if vol >= 200 and not clean_name(gap):   # unrecognized and unnamed: usually a scanning error
                continue
        year = re.match(r"[^()\n]{0,20}\n?\s*\((?:[^()]*?\s)?(1[789]\d\d|20\d\d)\)", text[m.end():m.end() + 60])
        if year and int(year[1]) > decided:
            continue
        name = clean_name(gap)
        out.setdefault(cite, (f"{name}, " if name else "") + cite + (f" ({year[1]})" if year else ""))
    return out


def read_statutes(text, from_table):
    """{key: display}. Federal code, Constitution, state codes, and named acts."""
    out, title = {}, None

    def add_usc(t, sec, sub):
        if 1 <= int(t) <= 54:
            s = f"{int(t)} U.S.C. § {sec}" + re.sub(r"\s|\(\d{4}\)", "", sub or "")
            out.setdefault(s, s)

    # federal statutes, line by line
    for line in text.split("\n"):
        line = line.rstrip()
        hits = list(USC.finditer(line))
        bare = re.sub(r"(?:[.·…]\s?){3,}.*$", "", line).strip()
        for h in hits:
            add_usc(h[1], h[2], h[3])
            title = h[1]
        head = USC_HEAD.search(bare)
        if head:
            title = head[1]
        elif from_table and title and not hits:
            sec = SECTION.match(line)
            if sec:                       # "§ 301" listed under a "11 U.S.C." heading
                add_usc(title, sec[1], sec[2])
            elif len(bare) > 12 and not re.match(r"^[\W\d]", bare) and not re.search(r"(?i)page|continued|statut", bare):
                title = None
    # the Constitution
    flat = tidy(text)
    for m in AMEND.finditer(flat):
        n = ORDINALS.get((m[1] or "").lower()) or (m[2] or "").upper()
        if n in ROMAN:
            out.setdefault(f"U.S. Const. amend. {n}", f"U.S. Const. amend. {n}")
    for m in ARTICLE.finditer(text):
        art, sec, named = m[2].upper(), m[3], "onst" in m[1]
        if not named and not from_table:
            continue
        if int(sec or 0) <= SECTIONS_IN.get(art, 0) and (art in SECTIONS_IN or (named and art in {"V", "VI", "VII"})):
            s = f"U.S. Const. art. {art}" + (f", § {sec}" if sec else "")
            out.setdefault(s, s)
    # state codes and named acts: only from a table, because in normal text there are too many false hits
    if from_table:
        for m in STATE_CODE.finditer(flat):
            code, sections = tidy(m[1]), [m[2]]
            rest = flat[m.end():]
            while True:                   # further "§ ..." lines under the same heading
                more = re.match(r"(?:\s?\(\w{1,4}\))*[\s.,;\d–-]*(?:passim)?[\s.,]*§+\s*(\d[\d.:-]*\d)", rest)
                if not more:
                    break
                sections.append(more[1])
                rest = rest[more.end():]
            if not re.match(r"U\.\s?S\.|United States|Internal Revenue|Bankruptcy", code):
                for sec in sections:
                    out.setdefault(f"{code} § {sec}".lower(), f"{code} § {sec}")
        acts = {}
        for m in ACT.finditer(flat):
            name = re.sub(r"^(?:(?:[IVXLivxl]+|[A-Z]{4,}|Vii+|Vi|Iv|Ix)\s+)+(?=[A-Z][a-z])", "", re.sub(r"^.*(?:,\s+The|\b(?:Statutes?|Regulations?|Provisions|Page|Continued|Other|Miscellaneous|See|Under|The|Rules?)\b[,:]?)\s+",
                          "", tidy(m[1]), flags=re.I))
            if 2 <= len(name.split()) <= 9 and not name.isupper() and not re.match(r"[A-Z]?\W?ship", name):
                acts[name + (" " + tidy(m[2]) if m[2] else "")] = 1
        for s in acts:
            if not any(o != s and o.endswith(" " + s) for o in acts):    # skip fragments of longer names
                out.setdefault(s.lower(), s)
    return out


def read_side(texts, case, scanned):
    """Union over one side's merits briefs."""
    prec, stat, table = {}, {}, bool(texts)
    for text in texts:
        toa = find_table(text)
        table = table and bool(toa)
        prec.update(read_precedents(toa or text, case))
        stat.update(read_statutes(toa or text, bool(toa)))
        if toa:   # scans lose characters, so add verified Supreme Court citations from the body
            for c, shown in read_precedents(text, case).items():
                if c in KNOWN:
                    prec.setdefault(c, shown)
            if scanned:
                stat.update({k: v for k, v in read_statutes(text, False).items() if k not in stat})
    return prec, stat, table


# ---------- main ----------
def choose_cases():
    """The cases to work on: those with facts and a place to look for briefs. Without --all, a random sample."""
    df = pd.read_csv(CASES, low_memory=False)
    ids = pd.read_csv(MATCHES).set_index("id")["archive_ids"].fillna("")
    df["archive_ids"] = df["id"].map(ids).fillna("")
    df = df[df["facts"].notna()]
    old = df[(df["term"] <= 2018) & (df["archive_ids"] != "")]
    new = df[df["term"] >= 2019]
    if not RUN_ALL:
        old, new = old.sample(PILOT_ARCHIVE, random_state=SEED), new.sample(PILOT_COURT, random_state=SEED)
    return pd.concat([old, new]).sort_values("id")


def process(case):
    """Do everything for one case and return its row of the output file."""
    if case.term <= 2018:
        source = "Internet Archive"
        briefs, how = archive_briefs(case, case.archive_ids.split(";"))
        briefs = case_fixes.apply(case.id, briefs, fetch)
    else:
        source = "supremecourt.gov"
        briefs, how = court_briefs(case)
    for text in list(briefs["R"]):       # a respondent may support the petitioner
        if SUPPORTS_PET.search(text[:2500]):
            briefs["R"].remove(text)
            briefs["P"].append(text)
    pp, ps, pt = read_side(briefs["P"], case, case.term <= 2018)
    rp, rs, rt = read_side(briefs["R"], case, case.term <= 2018)
    status = {(True, True): "both sides", (True, False): "petitioner only",
              (False, True): "respondent only", (False, False): "no briefs"}[(bool(briefs["P"]), bool(briefs["R"]))]
    dump = lambda d: json.dumps(sorted(d.values(), key=str.lower), ensure_ascii=False)
    return {"id": case.id, "term": case.term, "name": case.name, "oyez_url": case.oyez_url, "source": source,
                 "found_in": how, "brief_status": status,
                 "precedents": dump({**rp, **pp}), "statutes": dump({**rs, **ps}),
                 "precedents_both_sides": dump({k: pp[k] for k in pp if k in rp}),
                 "statutes_both_sides": dump({k: ps[k] for k in ps if k in rs}),
                 "petitioner_precedents": dump(pp), "respondent_precedents": dump(rp),
                 "petitioner_statutes": dump(ps), "respondent_statutes": dump(rs),
                 "n_precedents": len({**rp, **pp}), "n_statutes": len({**rs, **ps}),
                 "petitioner_table_found": pt, "respondent_table_found": rt}


def main():
    """Work through all cases and save the result only if none of them failed."""
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, ".gitignore"), "w") as f:
        f.write("*\n")          # keep the downloads out of git
    load_known()
    cases = choose_cases()
    print(f"{len(cases)} cases, {len(KNOWN)} known Supreme Court decisions", flush=True)
    rows, failed = [], []
    for i, case in enumerate(cases.itertuples(), 1):
        try:
            rows.append(process(case))
        except Exception as e:
            print("   ERROR:", case.id, type(e).__name__, e, flush=True)
            failed.append(case.id)
            continue
        print(f"{i}/{len(cases)} {case.id} {rows[-1]['brief_status']}: {rows[-1]['n_precedents']} precedents, {rows[-1]['n_statutes']} statutes", flush=True)
        if i % 25 == 0:
            pd.DataFrame(rows).to_csv(OUT + ".partial", index=False, encoding="utf-8-sig")
    if failed:
        sys.exit(f"{len(failed)} cases failed, so {OUT} was not replaced. Run again to retry: {failed}")
    out = pd.DataFrame(rows)
    out.to_csv(OUT + ".partial", index=False, encoding="utf-8-sig")
    os.replace(OUT + ".partial", OUT)
    print("Saved", OUT, len(out), "cases")
    if GAVE_UP:
        print(f"{len(GAVE_UP)} briefs could not be downloaded, so their cases are incomplete. Run again to retry them.")


if __name__ == "__main__":
    main()
