"""
The task given to every LLM: one prompt, one answer format, one set of inputs.

Run:    python run_models/llm_prompt.py
Input:  data/cases_with_citations_final.csv, data/cases_with_citations_final_llm.csv (same row order)
Output: data/llm_inputs.jsonl   one line per case: id, pilot (true for the 50 pilot cases), recent (true if
                                decided after CUTOFF), prompt

Only the prompt is sent to a model. It never contains the id, the outcome, the
case name, the term or the decision date. run_llm.py imports SYSTEM, SCHEMA and check() from this file.
"""
import json, re

INPUTS = "data/llm_inputs.jsonl"
PILOT_SIZE = 50
# The last day of the training data of GPT-5.6 Luna. It cannot have read about cases decided later ("recent")
CUTOFF = "2026-02-16"

# The definitions follow the code book of the Supreme Court Database (SCDB), which the labels come from:
# http://scdb.wustl.edu/documentation.php?var=decisionDirection and ?var=partyWinning
SYSTEM = """You predict how the Supreme Court of the United States decided a case. You are given the facts, the legal question, and the precedents and statutes that each side cited in its merits brief. Party names are replaced with "Petitioner" and "Respondent".

Rules:
- Use only the material in this prompt. Do not use any other information about this case, including anything you remember about its outcome, its vote, its opinions, its later history or commentary on it.
- Predict by legal reasoning alone: apply the cited precedents and statutes to the facts and the legal question, and weigh the arguments that each side could make from them.
- You may use general legal knowledge to understand what the cited precedents and statutes say.
- Do not try to identify the case. If you recognize it anyway, set aside what you know about the result and give the prediction that the legal reasoning supports.

Predict:

1. winner: the side that won in the Supreme Court.
- petitioner: the party that asked for review got a favorable result. The judgment below was reversed or vacated, at least in part.
- respondent: the judgment below was left in place. It was affirmed, the case was dismissed, or the Court divided equally.

2. decision_direction: the ideological direction of the Supreme Court's decision, as defined by the Supreme Court Database. Choose exactly one: "liberal" or "conservative". First decide which area the main issue belongs to, then which side the decision favors. The direction depends on who benefits from the decision, not on which Justices supported it.

Criminal procedure, civil rights, First Amendment, due process, privacy and attorneys
- liberal: for the person accused or convicted of a crime or denied a jury trial; for the civil rights or civil liberties claimant; for children, indigents, Native Americans or another underdog; for affirmative action; for women's abortion rights; for government neutrality toward religion; for disclosure under the Freedom of Information Act (except employment and student records); for accountability in campaign spending; for attorneys; against the government in due process claims; in takings cases, for the government and against the owner, unless the taking favors business.
- conservative: for the prosecution, the police or the prison; against the civil rights or civil liberties claimant; against children, indigents, Native Americans or another underdog; against affirmative action; for restrictions on abortion; for government support of religion; against disclosure under the Freedom of Information Act; against limits on campaign spending; against attorneys; for the government in due process claims; in takings cases, for the property owner and against the government.

Unions and economic activity
- liberal: for the government, including when the question is whether a government is liable; for unions, employees, consumers, injured persons, debtors, indigents, Native Americans or small businesses against large ones; for competition; for environmental protection; for the state in state tax cases; for a trial instead of arbitration; for a union against its own members; against a union in antitrust and closed shop cases.
- conservative: for business or employers; against government regulation; against the government when the question is whether it is liable; against unions, employees, consumers, injured persons, debtors, or small businesses against large ones; against antitrust enforcement; against environmental protection; for the business in state tax cases; for arbitration; for union members against their union; for a union in antitrust and closed shop cases.

Judicial power
- liberal: for the exercise of judicial power; for judicial review of administrative action.
- conservative: for limits on judicial power, for example no standing, no jurisdiction or deference to another body; against judicial review of administrative action.

Federalism
- liberal: for federal power; against the states; for the executive in disputes with Congress.
- conservative: for the states; against federal power; for Congress in disputes with the executive.

Federal taxation
- liberal: for the United States.
- conservative: for the taxpayer.

3. The vote. Predict both numbers, then calculate the margin from them.
- majority_votes: the number of Justices who voted with the majority. A concurrence counts as a majority vote.
- minority_votes: the number of Justices who dissented.
- normalized_vote_margin: (majority_votes - minority_votes) / (majority_votes + minority_votes), rounded to 3 decimals. For example, 9-0 gives 1.0, 6-3 gives 0.333 and 5-4 gives 0.111.
The Court has nine seats, but a Justice sometimes does not take part, for example because of a recusal, an illness or an empty seat. The two numbers can therefore add up to fewer than nine, such as 8-0 or 5-3, but never to more than nine. Do not count a Justice who did not take part in either number. If the Court divided equally, such as 4-4, both numbers are the same and the margin is 0.

4. justification: one or two sentences, at most 50 words, giving the main legal reason for the prediction. Name the cited precedent or statute that matters most.

Answer with the JSON object only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "winner": {"type": "string", "enum": ["petitioner", "respondent"]},
        "decision_direction": {"type": "string", "enum": ["liberal", "conservative"]},
        "majority_votes": {"type": "integer", "minimum": 3, "maximum": 9},
        "minority_votes": {"type": "integer", "minimum": 0, "maximum": 4},
        "normalized_vote_margin": {"type": "number", "minimum": 0, "maximum": 1},
        "justification": {"type": "string"},    # last, so that it is written after the prediction
    },
    "required": ["winner", "decision_direction", "majority_votes", "minority_votes", "normalized_vote_margin", "justification"],
    "additionalProperties": False,
}


# ---- Three versions of the input ----
# names: facts, question, and the citations by name (the version above)
# facts: facts and question only
# text:  like names, plus the text of what both sides cite (from fetch_texts.py)
TEXT_INPUTS = "data/llm_inputs_text.jsonl"
CHANGES = {
    "names": [],
    "facts": [
        ("You are given the facts, the legal question, and the precedents and statutes that each side cited in its merits brief.", "You are given the facts and the legal question."),
        ("apply the cited precedents and statutes to the facts and the legal question, and weigh the arguments that each side could make from them.", "apply the law to the facts and the legal question, and weigh the arguments that each side could make."),
        ("understand what the cited precedents and statutes say.", "find the precedents and statutes that matter."),
        ("Name the cited precedent or statute that matters most.", "Name the precedent or statute that matters most."),
    ],
    "text": [
        ("that each side cited in its merits brief.", "that each side cited in its merits brief. For most of those cited by both sides, you are also given the text: the opinion of the Court in the precedents, and the wording of the statutes."),
        ("- You may use general legal knowledge to understand what the cited precedents and statutes say.", "- Read the texts provided and base your reasoning on what they say. For the precedents and statutes given only by name, you may use general legal knowledge to understand what they say."),
    ],
}


def system_prompt(version):
    """The instructions for one input version: facts, names or text."""
    text = SYSTEM
    for old, new in CHANGES[version]:
        if text.count(old) != 1:
            raise SystemExit(f"The prompt has changed, check CHANGES: {old}")
        text = text.replace(old, new)
    return text


def load_cases(version):
    """Read the prompts of one input version. For 'facts' the citations are cut off."""
    with open(TEXT_INPUTS if version == "text" else INPUTS, encoding="utf-8") as f:
        cases = [json.loads(x) for x in f]
    if version == "facts":
        for c in cases:
            c["prompt"] = c["prompt"].split("\n\nPRECEDENTS\n")[0]
    return cases


def check(text):
    """Return (answer, None) if the model's text is a valid answer, otherwise (None, reason)."""
    try:
        a = json.loads(text)
    except (TypeError, ValueError):
        return None, "not JSON"
    if not isinstance(a, dict) or set(a) != set(SCHEMA["required"]):
        return None, "wrong fields"
    for k, rule in SCHEMA["properties"].items():
        if "enum" in rule and a[k] not in rule["enum"]:
            return None, f"bad {k}"
        if rule["type"] == "integer" and (type(a[k]) is not int or not rule["minimum"] <= a[k] <= rule["maximum"]):
            return None, f"bad {k}"
        if rule["type"] == "number" and (type(a[k]) not in (int, float) or not rule["minimum"] <= a[k] <= rule["maximum"]):
            return None, f"bad {k}"
    if not isinstance(a["justification"], str) or not a["justification"].strip():
        return None, "no justification"
    if a["majority_votes"] < a["minority_votes"] or a["majority_votes"] + a["minority_votes"] > 9:
        return None, "impossible vote"
    return a, None


# ---- Building the inputs ----

# Facts that describe the votes or opinions of Supreme Court Justices: (id, text, replacement)
EDITS = [
    ("1956-701", " Justice Felix Frankfurter issued a lengthy reservation, and Chief Justice Earl Warren together with Justices Hugo L. Black and William O. Douglas issued a strong dissent.", ""),
    ("1972-70-18", re.compile(r" The first time, Petitioner's attorney.*$", re.S), ""),
    ("1997-96-1925", "Then-Judge Samuel Alito dissented", "One judge dissented"),
    ("2000-98-942", "a unanimous court in an opinion by Justice Stephen J. Breyer certified", "the Court certified"),
    ("2000-98-942", "Justice Breyer wrote for the Court that", "The Court wrote that"),
    ("2005-05-204", "Justice Anthony Kennedy, the deciding vote in that case, wrote that", "One opinion in that case said that"),
    ("2022-21-1086", " by a 5-4 decision", ""),
]
JUSTICES = ("Black|Reed|Frankfurter|Douglas|Murphy|Jackson|Rutledge|Burton|Vinson|Clark|Minton|Warren|Harlan|Brennan|Whittaker|Stewart|White|"
            "Goldberg|Fortas|Marshall|Burger|Blackmun|Powell|Rehnquist|Stevens|O['’]Connor|Scalia|Kennedy|Souter|Thomas|Ginsburg|Breyer|"
            "Roberts|Alito|Sotomayor|Kagan|Gorsuch|Kavanaugh|Barrett")
# "Justice Kennedy", "Chief Justice Earl Warren". Judges of state courts keep their names
JUSTICE = re.compile(rf"\b(?:(?:Chief|Associate) )?Justice (?:(?!Respondent|Petitioner)[A-Z][a-z]+ )?(?:[A-Z]\. )?(?:{JUSTICES})\b")


def hide_justices(case_id, text):
    """Replace the names of Supreme Court Justices, and remove sentences that describe their votes."""
    for i, old, new in EDITS:
        if i == case_id:
            changed = old.sub(new, text) if hasattr(old, "sub") else text.replace(old, new)
            if changed == text:
                raise SystemExit(f"{i}: the text to edit was not found, check EDITS: {old}")
            text = changed
    return JUSTICE.sub("a Justice", text)


def citation(entry):    # "Terry v. Ohio, 392 U.S. 1 (1968)" -> "392 U.S. 1": the two briefs may spell the name differently
    found = re.findall(r"\d+ [A-Z][^,()]*? \d+(?=$|[,\s(])", entry)
    return found[-1] if found else entry


def by_side(both, petitioner, respondent):
    """Group the citations so that none is listed twice."""
    shared = {citation(e) for e in both}
    out = []
    for label, entries in [("Cited by both sides", both),
                           ("Cited by Petitioner only", [e for e in petitioner if citation(e) not in shared]),
                           ("Cited by Respondent only", [e for e in respondent if citation(e) not in shared])]:
        out.append(f"{label}: " + ("; ".join(entries) or "none"))
    return "\n".join(out)


def build_prompt(facts, question, row):
    """Put facts, legal question, precedents and statutes of one case together."""
    lists = lambda kind: [json.loads(row[c]) for c in (f"{kind}_both_sides", f"petitioner_{kind}", f"respondent_{kind}")]
    facts = re.sub(r"</?i>", "", facts)     # three cases have leftover HTML
    return (f"FACTS\n{facts.strip()}\n\nLEGAL QUESTION\n{question.strip()}\n\n"
            f"PRECEDENTS\n{by_side(*lists('precedents'))}\n\nSTATUTES AND CONSTITUTIONAL PROVISIONS\n{by_side(*lists('statutes'))}")


def main():
    """Check the dataset and write the prompt of every case."""
    # imported here and not at the top, because the HPC only needs the rest of this file
    import os, sys
    import pandas as pd
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build_dataset"))
    import mask_names

    read = lambda p: pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    final, llm = read("data/cases_with_citations_final.csv"), read("data/cases_with_citations_final_llm.csv")
    # the two files are matched by row, so make sure that the rows really belong together
    if len(final) != len(llm) or (final["petitioner_statutes"] != llm["petitioner_statutes"]).any() or \
            (final["respondent_statutes"] != llm["respondent_statutes"]).any():
        raise SystemExit("The two final files do not match row by row. Run merge_metadata.py again.")
    masker = mask_names.Masker(read("data/cases_with_facts.csv")["facts"])
    oyez_names = read("data/oyez_link_check.csv").set_index("id")["page_name"]

    empty = final.loc[(llm["facts"].str.strip() == "") | (final["question"].str.strip() == "") | (llm["precedents"] == "[]"), "id"].tolist()
    if empty:
        raise SystemExit(f"These cases have no facts, question or precedents: {empty}")

    cases = []
    for (_, f), (_, r) in zip(final.iterrows(), llm.iterrows()):
        question = masker.mask(f["question"], f["name"], oyez_names.get(f["id"], ""))
        cases.append({"id": f["id"], "pilot": False, "recent": f["date_decided"] > CUTOFF,
                      "prompt": build_prompt(hide_justices(f["id"], r["facts"]), JUSTICE.sub("a Justice", question), r)})

    # Pilot: every n-th case by prompt length, so that its tokens and cost stand for the whole data set.
    # Chosen without looking at the outcome
    order = sorted(range(len(cases)), key=lambda k: (len(cases[k]["prompt"]), cases[k]["id"]))
    for n in range(PILOT_SIZE):
        cases[order[int((n + 0.5) * len(order) / PILOT_SIZE)]]["pilot"] = True

    with open(INPUTS + ".partial", "w", encoding="utf-8") as out:
        for c in cases:
            out.write(json.dumps(c, ensure_ascii=False) + "\n")
    os.replace(INPUTS + ".partial", INPUTS)
    size = sorted(len(c["prompt"]) for c in cases)
    print(f"Saved {INPUTS}: {len(cases)} cases, {sum(c['pilot'] for c in cases)} for the pilot, {sum(c['recent'] for c in cases)} recent. "
          f"Prompt length: median {size[len(size) // 2]:,} characters, longest {size[-1]:,}")


if __name__ == "__main__":
    main()
