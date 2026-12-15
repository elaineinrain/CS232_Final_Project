"""
Corrections for nine cases whose briefs the general rules in extract_citations.py cannot read.
Each one was checked by hand. Used by extract_citations.py; there is nothing to run here.
"""
import re, urllib.parse

CODE = r"Internal\s*[:|]?\s*Rev[a-z]*\s+Code"
SUB = r"((?:\s?\(\w{1,2}\))*)"


def usc_style(t):
    """Write '28 U. S. Code' and 'Section 166 of the Internal Revenue Code' as U.S.C. citations."""
    t = re.sub(r"(\d{1,2})\s+U\.\s?S\.\s+Code,?", r"\1 U.S.C.", t)
    t = re.sub(r"Section\s+(\d{2,4})(?![\d.]*\d)" + SUB + r"\s+of\s+the\s+" + CODE, r"26 U.S.C. § \1\2", t)
    return re.sub(CODE + r"[\s—-]*§\s*(\d{2,4})" + SUB, r"26 U.S.C. § \1\2", t)


def fix_meyer(t):
    """'239 Fed. (2d) 797' and '26 U.S. C. 1952 ed., Sec. 812'."""
    t = re.sub(r"\bCITATION\s", "\n", t)
    t = re.sub(r"26\s+U\.\s?S\.\s?C\.\s+1952\s+ed[., ]+Sec\.\s*812", "26 U.S.C. § 812", t)
    return re.sub(r"\bF(?:ed)?\.\s*\(\s*(2d|3d)\s*\)", r"F.\1", t)


def apply(case_id, briefs, fetch):
    """Return the corrected {'P': [texts], 'R': [texts]} for one case."""
    def document(rec, name):
        safe = re.sub(r"[^\w.-]", "_", f"{rec} {name}_djvu.txt")
        text = fetch(f"https://archive.org/download/{rec}/{urllib.parse.quote(f'{rec} {name}_djvu.txt')}", f"archive/{safe}")
        if not text:
            raise RuntimeError(f"could not download {rec} {name}")
        return text

    def part(rec, length, start, end):
        """One brief out of a record that is a single file."""
        text = fetch(f"https://archive.org/download/{rec}/{rec}_djvu.txt", f"archive/{rec}.txt")
        if not text or len(text) != length:
            raise RuntimeError(f"{rec} is missing or has changed: check the positions in case_fixes.py")
        return text[start:end]

    # the file named "Brief" is only the cover; the brief itself is in the "Index" file after it
    if case_id == "1956-46":        # Herdman v. Pennsylvania Railroad
        rec = "micro_IA40386408_0266"
        briefs = {"P": [briefs["P"][0] + "\n" + document(rec, "06. Index")],
                  "R": [briefs["R"][0] + "\n" + document(rec, "11. Index")]}
    elif case_id == "1956-26":      # Leiter Minerals v. United States
        briefs["R"] = [document("micro_IA40386408_0240", "13. Index"), document("micro_IA40386408_0240", "15. Index")]
    elif case_id == "1956-4":       # NLRB v. Lion Oil
        briefs["R"] = [document("micro_IA40386408_0246", "8. Index")]
    # the file named "Appellants Brief" is the reply brief; the main brief is named "Motion"
    elif case_id == "1961-4":       # Brown Shoe v. United States
        briefs["P"] = [document("micro_IA40386410_0116", "18. Motion")]
    # single-file records that were cut off at the table of contents
    elif case_id == "2008-08-598":  # Bobby v. Bies
        briefs["P"] = [part("micro_IA40385015_0375", 856768, 669204, 764700)]
    elif case_id == "2013-12-1128":  # Medtronic v. Mirowski
        briefs["R"] = [part("micro_IA40385015_0884", 766819, 385904, 476000)]
    # unusual citation styles
    elif case_id == "1960-13":      # Meyer v. United States
        briefs["P"] = [fix_meyer(t) for t in briefs["P"]]
    if case_id in ("1956-46", "1961-323", "1971-70-28"):    # Herdman, Vaughan v. Atkinson, United States v. Generes
        briefs = {side: [usc_style(t) for t in texts] for side, texts in briefs.items()}
    return briefs
