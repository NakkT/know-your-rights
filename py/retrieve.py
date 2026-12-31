"""know.your.rights. retrieval: finds the passages that best answer a question.

Nothing here touches the web page, so the same file runs on the site and in the
test script (pipeline/eval.py).

Score for each chunk = a blend of three signals:
  1. semantic:  cosine similarity between the question vector and the chunk vector
  2. guide:     similarity between the question and the plain-English guide entry
                that explains this chunk's provision (bridges everyday words and legal text)
  3. keyword:   BM25, a classic word-overlap score, so exact terms like "habeas corpus" win
"""

import math
import re

WEIGHTS = {"semantic": 0.55, "guide": 0.3, "keyword": 0.15}


def match(pattern, text):
    """The first match as [whole, group 1, ...], or None.
    The web page swaps in the browser's own patterns, which understand more."""
    found = re.search(pattern, text)
    if not found:
        return None
    return [found.group(0)] + list(found.groups())


STOP = ("a an and are as at be by can could do does for from has have how i if in into is it its "
        "me my of on or our shall should so that the their them they this to us was we what when where which who why "
        "will with without would you your am any been being did there these those than then about").split()

NOT_A_WORD = re.compile("[^a-z0-9]+")


def singular(word):
    if word.endswith("ies"):
        word = word[:-3] + "y"
    if len(word) > 1 and word[-1] == "s" and word[-2] != "s":
        word = word[:-1]
    return word


def tokenize(text):
    return [singular(w) for w in NOT_A_WORD.split(text.lower()) if len(w) > 1 and w not in STOP]


class Index:
    """What BM25 needs to know about a set of texts."""

    def __init__(self, texts):
        self.tf = []  # for each text: how often each of its words appears
        self.lengths = []
        self.df = {}  # for each word: how many texts it appears in
        for text in texts:
            words = tokenize(text)
            counts = {}
            for w in words:
                counts[w] = counts.get(w, 0) + 1
            for w in counts:
                self.df[w] = self.df.get(w, 0) + 1
            self.tf.append(counts)
            self.lengths.append(len(words))
        self.n = len(self.tf)
        self.avg = sum(self.lengths) / self.n


def build_bm25(chunks):
    return Index(c["provision"] + " " + c["text"] for c in chunks)


def build_guide_bm25(guide):
    return Index(g["title"] + " " + g["plain"] + " " + " ".join(g["questions"]) for g in guide)


def bm25_scores(index, query, k1=1.4, b=0.75):
    words = []
    for w in tokenize(query):
        if w not in words:
            words.append(w)
    scores = []
    for i, counts in enumerate(index.tf):
        s = 0.0
        for w in words:
            f = counts.get(w)
            if not f:
                continue
            idf = math.log(1 + (index.n - index.df[w] + 0.5) / (index.df[w] + 0.5))
            s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * index.lengths[i] / index.avg))
        scores.append(s)
    return scores


def dot(a, matrix, row, dim):
    """The similarity of a and one row of a flat matrix."""
    offset = row * dim
    s = 0.0
    for x, y in zip(a, matrix[offset:offset + dim]):
        s += x * y
    return s


# Questions often name a provision outright ("What does the 14th amendment say?",
# "What is Title VII?"). Similarity search is poor at numbers, so those are read directly.
ORDINALS = ("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth "
            "fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth twenty-first twenty-second twenty-third "
            "twenty-fourth twenty-fifth twenty-sixth twenty-seventh").split()
ROMAN = "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv xvi xvii xviii xix xx xxi xxii xxiii xxiv xxv xxvi xxvii".split()


def to_number(word):
    w = "-".join(word.lower().split())
    digits = ""
    for c in w:
        if c not in "0123456789":
            break
        digits += c
    if digits:
        return int(digits)
    if w in ORDINALS:
        return ORDINALS.index(w) + 1
    if w in ROMAN:
        return ROMAN.index(w) + 1
    return 0


# Words that only ask for a provision's text ("What does the 14th amendment say?"). With
# nothing else to go on, its sections are quoted in their own order, Section 1 first.
ASKING = tokenize("amendment amendments article section title act say says mean means meaning explain "
                  "tell read text constitution ada vra civil voting rights us united states american disabilities 1964 1965 1990 "
                  + " ".join(ORDINALS).replace("-", " "))


def only_asks(question):
    return all([w in ASKING or to_number(w) > 0 for w in tokenize(question)])


def under(key):
    return lambda k: k == key or k.startswith(key + "-")


def title_section(n):
    """Section 703 belongs to Title VII, 1001 to Title X, and so on."""
    return lambda k: match(r"^sec-" + str(n) + r"\d\d$", k) is not None


def named_provision(question):
    """{"doc", "test"} when the question names one provision, else None.
    "missing" is set for an amendment that does not exist."""
    q = question.lower()
    for code in range(0x2010, 0x2016):  # the many kinds of dash
        q = q.replace(chr(code), "-")
    missing = {"doc": "constitution", "test": lambda k: False, "missing": True}
    if match(r"\b(?:thirt|fort|fift|sixt|sevent|eight|ninet)y[ -]\w+\s+amendment\b", q):
        return missing
    ordinal = r"(\d{1,2}(?:st|nd|rd|th)|twenty[ -](?:first|second|third|fourth|fifth|sixth|seventh)|" + "|".join(ORDINALS[:20]) + ")"
    m = match(r"\b" + ordinal + r"\s+amendment\b", q) or match(r"\bamendment\s+(\d{1,2}|[ivx]+)\b(?!')", q)
    if m:
        n = to_number(m[1])
        return {"doc": "constitution", "test": under("amend-" + str(n))} if 1 <= n <= 27 else missing
    m = match(r"\barticle\s+(\d|[iv]+)\b(?:[\s,]+section\s+(\d{1,2}))?", q)
    if m:
        n = to_number(m[1])
        if not 1 <= n <= 7:
            return None
        key = "art-" + str(n) + ("-sec-" + m[2] if m[2] else "")
        return {"doc": "constitution", "test": under(key)}
    doc = ("ada-1990" if match(r"\bada\b|disabilit", q)
           else "voting-rights-act-1965" if match(r"voting rights act|\bvra\b", q)
           else "civil-rights-act-1964" if match(r"civil rights act", q) else None)
    m = match(r"\bsection\s+(\d{1,4})\b", q)
    if m and doc:
        return {"doc": doc, "test": under("sec-" + m[1])}
    m = match(r"\btitle\s+(\d{1,2}|[ivx]+)\b", q)
    if m and doc != "voting-rights-act-1965":
        n = to_number(m[1])
        # Without the Act's name only Titles VI and VII are unmistakable: "Title II" could be
        # either Act, and "Title IX" usually means a 1972 education law.
        if not doc and n != 6 and n != 7:
            return None
        if 1 <= n <= (5 if doc == "ada-1990" else 11):
            return {"doc": doc or "civil-rights-act-1964", "test": title_section(n)}
    return None


def covers(key, provision_key):
    return provision_key == key or provision_key.startswith(key + "-")


def guide_map(chunks, guide):
    """Which guide entries explain each chunk. A guide key "amend-14-sec-1" covers chunks
    whose provision_key is exactly that or starts with it."""
    return [[gi for gi, g in enumerate(guide)
             if g["doc"] == c["doc"] and any([covers(k, c["provision_key"]) for k in g["keys"]])]
            for c in chunks]


# Scores come from asking everyday and off-topic questions (see pipeline/eval.py):
# below WEAK the question is not about any explainer, at STRONG or above it clearly is.
WEAK = 0.66
STRONG = 0.75
# Same idea for word overlap, used only when the embedding model is not available.
WEAK_KEYWORD = 4


def minmax(values):
    """Rescale scores to 0..1 across the candidates so the three signals can be blended."""
    low, high = min(values), max(values)
    span = high - low or 1
    return [(v - low) / span for v in values]


def search(qv, question, store, k=6):
    """qv is the question's vector (normalized), or None for keyword-only search.
    store holds chunks, vectors, guide, guide_vectors, guide_rows, dim, bm25, guide_bm25, gmap.

    Returns results, guide, guide_score and confidence ('clear', 'maybe' or 'none');
    "missing" is set when the question names an amendment that does not exist."""
    chunks, guide, gmap, dim = store["chunks"], store["guide"], store["gmap"], store["dim"]
    if qv:
        vectors = store["vectors"]
        sem = [dot(qv, vectors, i, dim) for i in range(len(chunks))]
        # guide similarity = best match among the entry's own vectors (meaning + sample questions)
        gsim = [-1] * len(guide)
        guide_vectors = store["guide_vectors"]
        for row, gi in enumerate(store["guide_rows"]):
            gsim[gi] = max(gsim[gi], dot(qv, guide_vectors, row, dim))
    else:
        # word overlap with the explainer, when the embedding model is not available
        sem = [0] * len(chunks)
        gsim = bm25_scores(store["guide_bm25"], question)
    kw = bm25_scores(store["bm25"], question)
    sem_n, kw_n, g_n = minmax(sem), minmax(kw), minmax(gsim)
    top_g = max(gsim)
    use_guide = top_g >= (WEAK if qv else WEAK_KEYWORD)
    best = gsim.index(top_g)
    # "Does the First Amendment apply to Facebook?" names a provision but is really about the gap.
    is_gap = use_guide and guide[best].get("kind") == "gap" and (not qv or top_g >= STRONG)
    named = None if is_gap else named_provision(question)

    def is_named(c):
        return named is not None and c["doc"] == named["doc"] and c.get("kind") != "note" and named["test"](c["provision_key"])

    in_order = named is not None and only_asks(question)
    w = WEIGHTS if qv else {"semantic": 0, "guide": 0.5, "keyword": 0.5}
    scored = []
    for i, c in enumerate(chunks):
        g = max([g_n[gi] for gi in gmap[i]]) if use_guide and gmap[i] else 0
        # editor's notes are useful context but should not outrank the law itself
        penalty = 0.9 if c.get("kind") == "note" else 1
        score = penalty * (w["semantic"] * sem_n[i] + w["guide"] * g + w["keyword"] * kw_n[i])
        if is_named(c):
            score += 10 + (len(chunks) - i if in_order else 0)
        if score > 0:
            scored.append({"i": i, "score": score, "semantic": sem[i], "keyword": kw[i], "guide": g})
    scored.sort(key=lambda s: (-s["score"], s["i"]))

    def with_chunk(s):
        result = dict(s)
        result["chunk"] = chunks[s["i"]]
        return result

    # Keep the answer focused: at most 2 chunks per provision, at most k overall.
    per = {}
    results = []
    for s in scored:
        c = chunks[s["i"]]
        key = c["doc"] + ":" + c["provision_key"]
        if per.get(key, 0) >= 2:
            continue
        per[key] = per.get(key, 0) + 1
        results.append(with_chunk(s))
        if len(results) >= k:
            break

    # The provision was asked for by name: explain that one, or just quote it.
    if results and is_named(results[0]["chunk"]):
        about = [gi for gi in range(len(guide)) if guide[gi].get("kind") != "gap"
                 and any([is_named(c) and gi in gmap[i] for i, c in enumerate(chunks)])]
        # The explainer about just this provision beats one that covers several.
        about.sort(key=lambda gi: (len(guide[gi]["keys"]), -gsim[gi], gi))
        # Asked for a whole Title, lead with its main rule rather than its definitions.
        main = guide[about[0]].get("main") if in_order and about else None
        if main:
            for at, r in enumerate(results):
                if is_named(r["chunk"]) and r["chunk"]["provision_key"] == main:
                    if at > 0:
                        results.insert(0, results.pop(at))
                    break
        return {"results": results, "guide": guide[about[0]] if about else None, "guide_score": 1, "confidence": "clear", "named": True}

    if named and named.get("missing"):
        return {"results": [], "guide": None, "guide_score": 0, "confidence": "none", "missing": True}
    if not use_guide:
        return {"results": results, "guide": None, "guide_score": max(0, top_g), "confidence": "none"}

    # Make sure the provision the explainer talks about is quoted first, so the card
    # and its citation always agree.
    covered = None
    for s in scored:
        if best in gmap[s["i"]]:
            covered = s
            break
    if covered:
        at = -1
        for position, r in enumerate(results):
            if r["i"] == covered["i"]:
                at = position
                break
        if at > 0:
            results.pop(at)
        if at != 0:
            results.insert(0, with_chunk(covered))
        if len(results) > k:
            results.pop()
    return {"results": results, "guide": guide[best], "guide_score": top_g, "confidence": "clear" if qv and top_g >= STRONG else "maybe"}
