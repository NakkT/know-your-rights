"""Quick retrieval check: asks sample questions and prints what the site would cite.

    python eval.py

Each test lists the provision a correct answer must cite in its top 3, and the second
list checks which explainer is shown, including when the honest answer is "no match".
"""

import json
import sys
from array import array

from embed import DATA, HERE, Embedder

sys.path.insert(0, str(HERE.parent / "py"))
import retrieve  # noqa: E402  (the very file the website runs)

# [question, provision that must be in the top 3]
TESTS = [
  ['Can the police search my car without a warrant?', 'amend-4'],
  ['Do I have freedom of speech?', 'amend-1'],
  ['Can I own a gun?', 'amend-2'],
  ['Do I have to talk to the police?', 'amend-5'],
  ['Can my employer fire me because of my religion?', 'sec-703'],
  ['Can women vote?', 'amend-19'],
  ['Can a restaurant refuse to serve me because of my race?', 'sec-201'],
  ['What rights do people with disabilities have at work?', 'sec-102'],
  ['Why do we have rights at all?', 'rights'],
  ['Is slavery legal?', 'amend-13'],
  ['Do I have the right to a lawyer?', 'amend-6'],
  ['Can soldiers live in my house?', 'amend-3'],
  ['Can I be held in jail without being charged?', 'art-1-sec-9'],
  ['What age can I vote?', 'amend-26'],
  ['Can they make me pass a literacy test to vote?', 'sec-4'],
  ['Does a store have to be wheelchair accessible?', 'sec-302'],
  ['Can a state treat me unequally?', 'amend-14'],
  ['Do I need to pay a tax to vote?', 'amend-24'],
  ['Is cruel punishment allowed?', 'amend-8'],
  ['Do I need to be Christian to run for office?', 'art-6'],
]

# [question, explainer id or None for "no clear match", provision quoted first (optional)]
ANSWERS = [
  # provisions asked for by name or number
  ['What does the 14th amendment say?', 'amend-14', 'amend-14-sec-1'],
  ['What is the 5th amendment?', 'amend-5', 'amend-5'],
  ['What is the fourth amendment?', 'amend-4', 'amend-4'],
  ['What does amendment XXI say?', 'amend-21', 'amend-21'],
  ['twenty-first amendment', 'amend-21', 'amend-21-sec-1'],
  ['What does amendment 23 say?', None, 'amend-23-sec-1'],
  ['What does the 14th amendment say about public debt?', 'amend-14', 'amend-14-sec-4'],
  ['What does article 2 section 4 say?', 'impeachment', 'art-2-sec-4'],
  ['What is Title VII?', 'cra-title-7', 'sec-703'],
  ['title III of the ADA', 'ada-title-3', 'sec-302'],
  ['What is the 28th amendment?', None],
  ['What is the thirty-first amendment?', None],
  # everyday questions that used to get the wrong explainer
  ['Can the president serve three terms?', 'amend-22', 'amend-22'],
  ['Who can vote?', 'who-can-vote'],
  ['Do I have to pay income tax?', 'amend-16', 'amend-16'],
  ['Can they deport me without a hearing?', 'amend-5', 'amend-5'],
  # topics these documents do not cover
  ['Do I have a right to an abortion?', 'gap-abortion'],
  ['Do I have a right to healthcare?', 'gap-healthcare'],
  ['Can my landlord evict me?', 'gap-housing'],
  ['Can I be jailed for debt?', 'gap-debt'],
  ['Can Facebook delete my posts?', 'gap-private'],
  ['Does the First Amendment apply to Facebook?', 'gap-private'],
  ['What is Title IX?', 'gap-title-ix'],
  ['Do I need ID to vote?', 'gap-voter-id'],
  # not about rights at all
  ['hello', None],
  ['How do I bake a chocolate cake?', None],
  ['What is the weather today?', None],
]

# Keyword-only mode (used until the model loads, or if it cannot).
KEYWORD = [['What is habeas corpus?', 'art-1-sec-9'], ['What does the 14th amendment say?', 'amend-14'], ['hello', None], ['best pizza near me', None]]


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def vectors(name):
    return memoryview(array("f", (DATA / name).read_bytes()))


def load_store():
    meta, chunks, guide = read("index.json"), read("chunks.json"), read("guide.json")
    return meta, {
        "chunks": chunks, "guide": guide, "dim": meta["dim"],
        "vectors": vectors("vectors.bin"), "guide_vectors": vectors("guide_vectors.bin"),
        "guide_rows": meta["guide_rows"], "bm25": retrieve.build_bm25(chunks),
        "guide_bm25": retrieve.build_guide_bm25(guide), "gmap": retrieve.guide_map(chunks, guide),
    }


def covers(key, want):
    return key == want or key.startswith(want + "-")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    meta, store = load_store()
    chunks = store["chunks"]
    embed = Embedder()

    def ask(q):
        return retrieve.search(embed([meta["query_prefix"] + q])[0].tolist(), q, store)

    passed = 0
    for q, want in TESTS:
        r = ask(q)
        ok = any(covers(x["chunk"]["provision_key"], want) for x in r["results"][:3])
        passed += ok
        cited = "\n      ".join(f"{x['chunk']['doc_short']} | {x['chunk']['provision']} (p. {', '.join(x['chunk']['printed_pages'])})" for x in r["results"][:3])
        title = r["guide"]["title"] if r["guide"] else None
        print(f"{'PASS' if ok else 'FAIL'}  {q}\n      guide: {title}\n      {cited}")
    print(f"\n{passed}/{len(TESTS)} questions cite the expected provision in the top 3")

    right = 0
    for q, want, *first in ANSWERS:
        r = ask(q)
        top = r["results"][0]["chunk"]["provision_key"] if r["results"] else ""
        got = r["guide"]["id"] if r["guide"] else None
        ok = got == want and (not first or covers(top, first[0]))
        right += ok
        print(f"{'PASS' if ok else 'FAIL'}  {q} -> {got or 'no clear match'} ({r['confidence']}), quotes {top or 'nothing'}")
    print(f"\n{right}/{len(ANSWERS)} questions get the expected explainer")

    behaved = 0
    for q, want in KEYWORD:
        r = retrieve.search(None, q, store)
        got = r["guide"]["id"] if r["guide"] else None
        ok = got == want and (bool(want) or r["confidence"] == "none")
        behaved += ok
        print(f"{'PASS' if ok else 'FAIL'}  keyword only: {q} -> {got or 'no clear match'}")
    print(f"\n{behaved}/{len(KEYWORD)} keyword-only questions behave")

    # Every note must point at something that exists.
    lost = [k for k in read("notes.json")
            if not any(c["doc"] == k or covers(f"{c['doc']}:{c['provision_key']}", k) for c in chunks)]
    if lost:
        print("notes that match nothing:", ", ".join(lost))
    good = passed == len(TESTS) and right == len(ANSWERS) and behaved == len(KEYWORD) and not lost
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
