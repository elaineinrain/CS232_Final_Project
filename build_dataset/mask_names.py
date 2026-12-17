"""
Replace party names in the facts with "Petitioner" and "Respondent", so that a model cannot simply
recognize the case. Used by merge_metadata.py; there is nothing to run here.

The names come from the case title and the title of its Oyez page. The United States, the states,
foreign countries and federal agencies stay as they are: they say what kind of case it is, not which one.
"""
import collections, difflib, re

STATES = ("Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|"
          "Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|"
          "Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|"
          "Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|"
          "West Virginia|Wisconsin|Wyoming|Puerto Rico|Guam|District of Columbia")
# STATE: a party that is a state, e.g. "Commonwealth of Virginia". PLACES: the single words of the state names.
# PUBLIC: the United States, federal agencies and foreign countries. These parties keep their names
STATE = re.compile(rf"(?i)(?:(?:the\s+)?(?:state|commonwealth|people|territory)(?:\s+of(?:\s+the\s+state\s+of)?)?\s*)?(?:{STATES})?")
PLACES = set(w.lower() for s in STATES.split("|") for w in s.split())
PUBLIC = re.compile(r"(?i)^(?:the\s+)?(?:united states|u\.? ?s\.?\b|federal\b(?!.*\bbanks?\b)|national labor|nlrb|nlra|fcc|ftc|fda|epa|irs|ins|sec|eeoc|ferc|fbi|doj|nasa|"
                    r"internal revenue|securities (?:and|&) exchange|interstate commerce|equal employment|environmental protection|"
                    r"immigration (?:and|&)|food (?:and|&) drug|nuclear regulatory|consumer (?:product|financial)|labor board|"
                    r"commissioner of internal|department of (?!.*(?:" + STATES + r"))|secretary of|office of personnel|postal service|army|navy|republic of|islamic republic)")
# ORG: words that show that a party is an organization and not a person. SUFFIX: endings such as ", Inc."
ORG = re.compile(r"(?i)\b(?:inc|incorporated|co|corp|corporation|company|companies|ltd|limited|llc|l\.l\.c|llp|l\.p|lp|plc|s\.?a\.?s?|n\.?v|gmbh|"
                 r"board|commission|department|dept|division|bureau|agency|authority|office|court|university|college|school|schools|district|city|county|town|"
                 r"township|village|borough|parish|state|states|united|national|american|union|brotherhood|association|assn|assoc|associates|federation|league|society|"
                 r"council|committee|foundation|fund|trust|bank|insurance|railroad|railway|r\.r|ry|airlines?|lines|hospital|center|centers|church|"
                 r"tribe|tribes|nation|band|indians|community|communities|industries|international|systems|services?|group|partners|partnership|"
                 r"party|press|publishing|times|workers|local|club|institute|museum|academy|clinic|health|stores?|products|laboratories|"
                 r"pharmaceuticals?|technologies|enterprises|holdings?|investments?|bancorp|financial|motors?|oil|gas|steel|power|electric|energy)\b")
SUFFIX = re.compile(r"(?i)[,\s]+(?:inc|incorporated|co|corp|corporation|company|companies|ltd|limited|llc|l\.l\.c|llp|l\.l\.p|l\.p|lp|plc|s\.a|n\.v|n\.a|p\.c|assn|et al|et ux|et vir)\.?$")
# ROLE: descriptions after a name, e.g. ", Warden" or "et al.". They are cut off
ROLE = re.compile(r"(?i),?\s+(?:et\s+al\b|et\s+ux\b|et\s+vir\b|petitioners?\b|respondents?\b|appell\w+\b|aka\b|a/k/a|dba\b|d/b/a|doing business|by and through|"
                  r"by (?:his|her|their|its)\b|as (?:next|president|representative|trustee|administrat|executor|personal)|on behalf|individually|in (?:his|her) official|ex rel\b|a minor)"
                  r"|,\s*(?:(?:acting|chief|former|associate|deputy|assistant|interim|united states|u\.s\.|chapter \d+|state|district|county|prosecuting|city)\s+)*"
                  r"(?:warden|secretary|attorney|director|commissioner|superintendent|administrat\w+|governor|sheriff|execut\w+|trustee|guardian|chairman|chair|president|"
                  r"judge|clerk|mayor|comptroller|treasurer|receiver|postmaster|register|registrar|collector|controller|general|marshal|principal|parents?|chief|solicitor|successor|member|lieutenant|major|colonel|under)\b")
# first names that are also ordinary words
FIRST_OK = set("will mark grant art bill rich frank may rose faith hope grace dean earl duke king pat rob sue ray drew chase chance miles".split())
BOTH = "BothSides"      # a name shared by both parties, e.g. Kramer v. Kramer; shown as "one party"
TITLES = r"(?:(?:Mr|Mrs|Ms|Dr|Prof|Rev|Sgt|Lt|Capt|Col|Gen|Messrs)\.?\s+)?"
# never masked on their own
KEEP = {"the", "and", "for", "of", "a", "an", "in", "on", "to", "at", "by", "de", "la", "du", "van", "von", "el", "no"}


# parties sued because of their office: the person changes, so the name alone does not show that it is the same case
OFFICIAL = re.compile(r"(?i)\b(?:warden|secretary|attorney|director|commissioner|superintendent|administrator|governor|sheriff|chief|chairman|president|judge|clerk|"
                      r"mayor|comptroller|treasurer|collector|register|registrar|general|marshal|solicitor|postmaster|controller|commandant|officer|acting)\b")


class Masker:
    """Holds how often each word is used in all the facts, and masks names with the help of these counts."""
    def __init__(self, all_facts):
        """Count how common each word is, so that ordinary words in company names are left alone."""
        self.lower, self.cases, self.pairs = collections.Counter(), collections.Counter(), collections.Counter()
        for text in all_facts:
            found = set(re.findall(r"[A-Za-z][\w'’&-]*", text))
            self.lower.update(w for w in found if w[0].islower())
            self.cases.update({w.lower() for w in found})
            self.pairs.update({m.lower() for m in re.findall(r"(?=\b([A-Z][\w'-]+ [A-Z][\w'-]+))", text)})

    def distinctive(self, word, limit=40):
        """Is this word rare enough to point to one party? Common words, places and words such as 'Company' are not."""
        w = word.lower()
        return (len(w) >= 3 and w not in KEEP and w not in PLACES and not ORG.fullmatch(word)
                and self.lower[w] <= 3 and self.cases[w] <= limit)

    def variants(self, party):
        """Every way one party may be written in the facts."""
        party = party.replace("’", "'").strip(" .,;")
        m = ROLE.search(party)
        core = (party[:m.start()] if m else party).strip(" .,;")
        out = set()
        if not core or STATE.fullmatch(core) or PUBLIC.match(core):
            return out
        if core.isupper() and len(core) > 4 or core == core.title():
            core = core.title() if not re.search(r"[a-z][A-Z]", core) else core
        for piece in re.split(r"\s+(?:and|&)\s+(?=[A-Z])", core) if not ORG.search(core) else [core]:
            words = [w for w in re.findall(r"[A-Za-z0-9][\w.'’&-]*", piece) if not re.fullmatch(r"(?i)jr\.?|sr\.?|ii|iii|iv", w)]
            if not words:
                continue
            out.add(piece)
            if ORG.search(piece):
                short = piece
                while SUFFIX.search(short):
                    short = SUFFIX.sub("", short)
                    out.add(short)
                # leading words, as long as they contain something distinctive: "Brown Shoe", "Medtronic"
                short_words = short.split()
                for n in range(1, min(4, len(short_words)) + 1):
                    head = " ".join(short_words[:n]).strip(",")
                    if n == 1 and self.distinctive(head) or n > 1 and any(self.distinctive(w.strip(",")) for w in short_words[:n]) \
                            and short_words[n - 1].lower() not in KEEP:
                        out.add(head)
                # two ordinary words that form a name: "Western Union", "State Farm"
                pair = " ".join(short_words[:2])
                if len(short_words) > 1 and all(len(w) >= 4 and w[0].isupper() and w.isalpha() and w.lower() not in PLACES for w in short_words[:2]) \
                        and 0 < self.pairs[pair.lower()] <= 3:
                    out.add(pair)
                # any rare word in the name: "School District of Abington Township"
                out |= {w.strip(",") for w in short_words if len(w.strip(",")) >= 5 and self.distinctive(w.strip(","), 8) and self.lower[w.strip(",").lower()] == 0}
                place = re.search(r"(?i:city|town|village|borough|township|city and county|city council)\s+of\s+([A-Z][\w.]+(?:\s[A-Z][\w.]+)?)", piece)
                if place and not STATE.fullmatch(place[1]):
                    out.add(place[1])
                # "City of Madison" -> also "Madison"
                place = re.match(r"(?i)(?:city|town|village|borough|county|township)\s+of\s+([A-Z][\w. ]+)", piece)
                if place and not STATE.fullmatch(place[1].strip()):
                    out |= {place[0], place[1].strip()}
                place = re.match(r"([A-Z][\w. ]+?)\s+(?:County|City|Township|Parish)\b", piece)
                if place and not STATE.fullmatch(place[1].strip()):
                    out |= {place[0], place[1].strip()}
            else:
                last = words[-1]
                if last.lower() not in PLACES and len(last) >= 2:
                    out |= {last, last + "s"} if last[-1] != "s" else {last, last + "es"}
                if len(words) > 1 and len(words[0].strip(".")) >= 4 and words[0].lower() not in FIRST_OK | PLACES and self.cases[words[0].lower()] < 400:
                    out.add(words[0])
        return {v.strip(" .,;") for v in out if len(v.strip(" .,;")) >= 2 and v.lower() not in KEEP and not PUBLIC.match(v)
                and not STATE.fullmatch(v.strip(" .,;"))}

    def sides(self, title):
        """Split a case title into petitioner and respondent. 'In re Smith' has only one side."""
        parts = re.split(r"\s+v(?:\.|s\.?)?\s+|(?<=al)\.v\.\s", title, maxsplit=1)
        if len(parts) == 1:
            return re.sub(r"(?i)^\s*(?:in\s+re|ex\s+parte|matter\s+of)\s+", "", title), ""
        return parts

    def mask(self, facts, title, oyez_title=""):
        """Return the facts with the names of both parties replaced. `title` and `oyez_title` are two ways the case is named."""
        left, right = (self.variants(s) for s in self.sides(title))
        if oyez_title:
            a, b = self.sides(oyez_title)
            shared = lambda x, y: len(set(re.findall(r"\w{4,}", x.lower())) & set(re.findall(r"\w{4,}", y.lower())))
            l, r = self.sides(title)
            if shared(a, r) + shared(b, l) > shared(a, l) + shared(b, r):      # the two titles are in opposite order
                a, b = b, a
            left |= self.variants(a)
            right |= self.variants(b)
        # label: every way a name is written -> who it is
        label = {}
        for names, who in ((left, "Petitioner"), (right, "Respondent")):
            for v in names:
                label[v.lower()] = BOTH if label.get(v.lower(), who) != who else who
        text = facts.replace("’", "'")
        for _ in range(2):      # the second round uses abbreviations defined in the text
            if label:
                names = sorted(label, key=len, reverse=True)
                pattern = re.compile(TITLES + r"(?<![\w$])((?i:" + "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in names) + r"))(?![\w])")

                def swap(m):
                    if not (m[1][0].isupper() or m[1][0].isdigit() or any(c.isupper() for c in m[1])):
                        return m[0]
                    return label[re.sub(r"\s+", " ", m[1].lower())]
                text = pattern.sub(swap, text)
            new = {}
            for who, short in re.findall(r"(Petitioner|Respondent|BothSides)(?:,?\s+(?:Inc|Co|Corp|LLC|Ltd|L\.P|LP|Company|Corporation)\b\.?)?,?\s*\((?:the\s+)?[\"“']?([A-Z][\w&.'-]{1,20}(?:\s[A-Z][\w&.'-]{1,20})?)[\"”']?\)", text):
                if short not in ("Petitioner", "Respondent", BOTH) and not PUBLIC.match(short) and not STATE.fullmatch(short):
                    new[short.lower()] = who
            if not new:
                break
            label = new
        who = r"(Petitioner|Respondent|BothSides)"
        text = re.sub(who + r"\.(?=\s+[a-z(]|[,;'])", r"\1", text)         # left over from "Inc."
        # first names in front of a replaced surname ("Geraldine Respondent"), then the same first name alone
        first = {}

        def drop_first(m):
            w = m[1]
            if self.lower[w.lower()] > 3 or w.lower() in PLACES | FIRST_OK | KEEP or ORG.fullmatch(w) or w in ("Petitioner", "Respondent", BOTH):
                return m[0]
            if re.fullmatch(r"(?i)(?:when|after|before|while|because|although|however|since|both|then|if|but|thus|in|as|eventually|subsequently|finally|meanwhile|also|under|on|at|where|whether|justice|president|senator|judge|governor|officer|sheriff|congress|american|indian)", w):
                return m[0]
            if len(w) >= 3:
                first[w] = m[2]
            return m[2]
        for _ in range(3):      # first and middle names
            text = re.sub(r"\b([A-Z][a-z]+(?:-[A-Z][a-z]+)?)\s+(?:[A-Z]\.\s+)?(Petitioner|Respondent|BothSides)\b", drop_first, text)
        for w, label_ in first.items():
            text = re.sub(rf"\b{w}\b(?!\s+[A-Z][a-z])", label_, text)
        text = re.sub(who + r"\s*\((?:the\s+)?[\"“']?\1[\"”']?\)", r"\1", text)
        for _ in range(3):      # "John Petitioner", "Petitioner Petitioner", "Petitioner, Inc."
            text = re.sub(rf"\b{who}(?:\s+(?:[A-Z]\.\s+)?\1\b)+", r"\1", text)
            text = re.sub(rf"\b{who}\s+(?:[A-Z][a-z]+|[A-Z]\.)\s+\1\b", r"\1", text)
            text = re.sub(rf"\b{who},?\s+(?:Inc|Co|Corp|LLC|Ltd|L\.P|LP|Jr|Sr|Incorporated|Corporation|Company|S\.A|N\.V|P\.C)\b\.?(?=[\s,;)'])", r"\1", text)
        text = re.sub(r"\b(Petitioner|Respondent) of \1\b", r"\1", text)
        text = re.sub(r"(^|[.!?]\s+)BothSides\b", r"\1One party", text)
        return re.sub(r"\bBothSides\b", "one party", text)

    # ---------- earlier rulings in the same case, listed among the precedents ----------
    def title_words(self, side):
        """(rare words, all words, is it a person) for one side of a case title."""
        m = ROLE.search(side)
        core = (side[:m.start()] if m else side).replace("’", "'").strip(" .,;")
        every = {w.lower().strip(".'") for w in re.findall(r"[A-Za-z][\w.'-]*", core)} - KEEP - {"et", "al", "ex", "rel", "jr", "sr", "inc", "co", "corp", "ltd", "llc", "v", ""}
        person = not ORG.search(core) and not PUBLIC.match(core) and not STATE.fullmatch(core)
        if person:      # the surname only
            names = [w for w in re.findall(r"[A-Za-z][\w.'-]*", core) if not re.fullmatch(r"(?i)jr\.?|sr\.?|ii|iii|iv|et|al\.?", w)]
            rare = {names[-1].lower()} - PLACES if names and len(names[-1]) >= 3 else set()
        else:
            rare = {w for w in every if len(w) >= 4 and w not in PLACES and not ORG.fullmatch(w) and self.lower[w] <= 3 and self.cases[w] <= 60
                    and not PUBLIC.match(core)}
        return rare, every, person, bool(STATE.fullmatch(core))

    def count_opponents(self, precedent_lists):
        """How many different opponents each party word has in all the lists: tells repeat players from one-time parties."""
        self.opponents = collections.defaultdict(set)
        for entry in {e for entries in precedent_lists for e in entries}:
            m = re.match(r"(.+?),\s+\d+\s", entry)
            sides = [re.findall(r"[a-z][a-z'-]{2,}", s.lower()) for s in self.sides(m[1])] if m else []
            if len(sides) == 2 and all(sides):
                for a, b in (sides, sides[::-1]):
                    key = "state" if set(b) & ({"state", "people", "commonwealth"} | PLACES) else b[-1]
                    for w in set(a):
                        self.opponents[w].add(key)

    def own_rulings(self, precedents, title, oyez_title, decided):
        """The entries of a precedent list that are earlier rulings in the case itself."""
        titles = [[self.title_words(s) for s in self.sides(t)] for t in (title, oyez_title) if t]
        officials = {w for s in self.sides(title) if OFFICIAL.search(s) for w in self.title_words(s)[0]}
        out = []
        for entry in precedents:
            m = re.match(r"(.+?),\s+\d+\s+(\S+).*?(?:\((\d{4})\))?$", entry)
            if not m:
                continue        # no case name
            gap = decided - int(m[3]) if m[3] else None
            lower_court = not m[2].startswith("U.S")
            parts = [{w.lower().strip(".'") for w in re.findall(r"[A-Za-z][\w.'-]*", p)} - KEEP - {"et", "al", "ex", "rel", "inc", "co", "corp", "ltd", "llc", "v", ""}
                     for p in self.sides(m[1])]

            def rare_match(side, words):
                """A rare word of our party is among the words, or a long word that is spelled almost the same."""
                return any(r in words or len(r) >= 7 and any(len(w) >= 7 and difflib.SequenceMatcher(None, r, w).ratio() >= .88 for w in words) for r in side[0])

            def loose_match(side, words):
                """Most of the words agree, or both are a state."""
                if side[3] and words & {"state", "people", "commonwealth"}:
                    return True
                return bool(words) and len(words & side[1]) / len(words) >= .6

            # a name without spaces, punctuation and "Inc."
            squash = lambda x: re.sub(r"[^a-z0-9]|^the\s", "", re.sub(r"\b(?:inc|co|corp|ltd|llc)\b", "", x.lower()))
            names = [squash(p) for p in self.sides(m[1])]

            def same():
                """Is this entry about the same dispute as our case?"""
                for t in (title, oyez_title):       # exactly the same two names
                    own = [squash(p[:ROLE.search(p).start()] if ROLE.search(p) else p) for p in self.sides(t)]
                    if all(len(n) >= 3 for n in own) and sorted(own) == sorted(names) and any(a[0] | b[0] for a, b in titles):
                        return True
                for a, b in titles:
                    for x, y in ((a, b), (b, a)):
                        hit, other = [p for p in parts if rare_match(x, p)], None
                        if not hit or len(parts) < 2:
                            continue
                        common = max((self.cases[r] for r in x[0]), default=0)
                        other = parts[1] if parts[0] is hit[0] else parts[0]
                        if rare_match(y, other):
                            return True
                        if loose_match(y, other) and (gap is None or gap <= 20):
                            return True
                        # only one side agrees: enough for a party that is rarely in court, such as a defendant
                        known = {r for r in x[0] if r in hit[0]}
                        if not known or known & officials:
                            continue
                        # a prisoner against a warden: the earlier ruling is "State v. ..." or "People v. ..."
                        if x[2] and other and other <= {"state", "people", "commonwealth"} | PLACES and common <= 25 \
                                and OFFICIAL.search(title) and (gap is None or gap <= 20):
                            return True
                        rivals = min(len(self.opponents[r]) for r in known)
                        if rivals <= 4 and (gap is None or gap <= 20) or rivals <= 15 and x[2] and lower_court and gap is not None and gap <= 3:
                            return True
                return False
            if same():
                out.append(entry)
        return out
