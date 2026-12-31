"""know.your.rights.: the website side of the RAG pipeline.

1. load the vector store (chunks.json + vectors.bin + guide)
2. turn the question into a vector with the same embedding model the index was built with
3. retrieve the closest passages (retrieve.py)
4. compose the answer: plain meaning + why it exists + quoted sources with page links
5. optional: send only those passages to Claude with the visitor's own API key
"""

import asyncio
import json
from array import array

import js
from jsffi import to_js

import retrieve

ANTHROPIC_API = "https://api.anthropic.com/v1/messages?beta=true"
KEY_STORE = "kyr-anthropic-key"
TRANSFORMERS = js.URL.new("vendor/transformers/", js.location.href).href


def browser_match(pattern, text):
    found = js.RegExp.new(pattern).exec(text)
    if not found:
        return None
    # a group that matched nothing comes back as "undefined", which counts as empty
    return [found[i] or None for i in range(len(found))]


retrieve.match = browser_match


def find(selector, inside=None):
    return (inside or js.document).querySelector(selector)


def element(tag, text=None, css=None):
    node = js.document.createElement(tag)
    if text is not None:
        node.textContent = text
    if css:
        node.className = css
    return node


def options(**values):
    """A plain browser object, for the functions that take options."""
    result = js.Object.new()
    for name, value in values.items():
        setattr(result, name, value)
    return result


status_line = find("#status")
log = find("#log")


class state:
    store = None
    meta = None
    embedder = None  # None until the model is ready
    embed_failed = False
    session_key = ""  # kept in memory only: closing or reloading the page forgets it
    loaded = False


waiting = []  # keyword-only answers to redo once the model is ready
store_done = asyncio.Event()

EXAMPLES = [
    "Can the police search my car without a warrant?",
    "Do I have to talk to the police?",
    "Do I have freedom of speech?",
    "Can my boss fire me because of my religion?",
    "Can a restaurant refuse to serve me because of my race?",
    "Why do we have rights at all?",
    "What rights do people with disabilities have at work?",
    "Can women vote? When did that start?",
]


def set_status(text):
    status_line.textContent = text


def start(coroutine):
    asyncio.create_task(coroutine)


async def read_bytes(name):
    await js.save_file("data/" + name, name)
    with open(name, "rb") as f:
        return f.read()


async def read_json(name):
    return json.loads((await read_bytes(name)).decode())


async def load_store():
    meta, chunks, guide, notes, vectors, guide_vectors = await asyncio.gather(
        read_json("index.json"), read_json("chunks.json"), read_json("guide.json"),
        read_json("notes.json"), read_bytes("vectors.bin"), read_bytes("guide_vectors.bin"))
    state.meta = meta
    state.store = {
        "chunks": chunks, "guide": guide, "notes": notes, "dim": meta["dim"],
        "vectors": memoryview(array("f", vectors)),
        "guide_vectors": memoryview(array("f", guide_vectors)),
        "guide_rows": meta["guide_rows"],
        "bm25": retrieve.build_bm25(chunks),
        "guide_bm25": retrieve.build_guide_bm25(guide),
        "gmap": retrieve.guide_map(chunks, guide),
    }
    render_sources(chunks)


async def load_model():
    try:
        library = await js.load_module(TRANSFORMERS + "transformers.min.js")
        env = library.env
        env.allowLocalModels = False
        env.backends.onnx.wasm.wasmPaths = TRANSFORMERS
        state.embedder = await library.pipeline("feature-extraction", state.meta["model"], options(dtype=state.meta["dtype"]))
        chunks = state.store["chunks"]
        documents = len(set([c["doc"] for c in chunks]))
        set_status(f"Ready. Searching {len(chunks)} passages from {documents} official documents.")
    except Exception as error:
        state.embed_failed = True
        js.console.warn("embedding model failed to load, using keyword search", str(error))
        set_status("The meaning-based search model could not load, so answers use keyword search only.")
    redo = list(waiting)
    waiting.clear()
    for question, answer in redo:
        await finish(question, answer)


async def embed_question(question):
    if not state.embedder:
        return None
    meta = state.meta
    output = await state.embedder(to_js([meta["query_prefix"] + question]), options(pooling=meta["pooling"], normalize=meta["normalize"]))
    return list(output.data)


def render_sources(chunks):
    documents = []  # in the order the documents first appear
    by_id = {}
    for c in chunks:
        if c["doc"] not in by_id:
            by_id[c["doc"]] = {"id": c["doc"], "title": c["doc_title"], "publisher": c["publisher"], "url": c["url"].split("#")[0], "n": 0}
            documents.append(by_id[c["doc"]])
        by_id[c["doc"]]["n"] += 1
    listing = find("#source-list")
    for d in documents:
        item = element("li")
        link = element("a", d["title"])
        link.href = d["url"]
        link.target = "_blank"
        link.rel = "noopener"
        note = state.store["notes"].get(d["id"]) or ""
        about = element("span", f" {d['publisher']}. {d['n']} passages. {note}", "muted small")
        item.append(link, about)
        listing.append(item)


def span(pages):
    return f"{pages[0]}-{pages[-1]}" if len(pages) > 1 else f"{pages[0]}"


def page_text(c):
    pages = c["printed_pages"]
    if "Stat." in pages[0]:
        label = ", ".join(pages)
    else:
        label = ("pages " if len(pages) > 1 else "page ") + span(pages)
    in_pdf = c["url"].endswith(".pdf") or ".pdf#" in c["url"]
    return label + (f" (PDF page {span(c['pdf_pages'])})" if in_pdf else "")


def note_for(c):
    """What has changed since the quoted text was printed: a note for the provision if there
    is one, otherwise the note for the whole document."""
    notes = state.store["notes"]
    keys = []
    for key in notes:
        at = key.find(":")
        if at > 0 and key[:at] == c["doc"] and retrieve.covers(key[at + 1:], c["provision_key"]):
            keys.append(key)
    keys.sort(key=lambda key: -len(key))
    if c.get("kind") == "note":
        return ""
    return (notes[keys[0]] if keys else "") or notes.get(c["doc"]) or ""


def shortened(text):
    """At most 700 characters, ending on a whole word."""
    if len(text) <= 700:
        return text
    cut = text[:700]
    for i in range(len(cut) - 1, -1, -1):
        if cut[i].isspace():
            cut = cut[:i]
            break
    return cut + " ..."


def cite_item(result, number):
    c = result["chunk"]
    item = element("li")
    item.value = number
    head = element("div", css="cite-head")
    head.append(element("strong", f"{c['doc_short']}, {c['provision']}"), element("span", page_text(c), "page"))
    quote = element("blockquote", shortened(c["text"]))
    link = element("a", f"Open the official PDF at this page ({c['publisher']})" if ".pdf" in c["url"] else f"Open the official text ({c['publisher']})")
    link.href = c["url"]
    link.target = "_blank"
    link.rel = "noopener"
    link.className = "src-link"
    item.append(head, quote)
    note = note_for(c)
    if note:
        item.append(element("p", f"Note: {note}", "cite-note small"))
    item.append(link)
    return item


def render_answer(question, res, replaces=None):
    node = find("#answer-tpl").content.cloneNode(True)
    answer = node.querySelector(".answer")

    def get(selector):
        return answer.querySelector(selector)

    def put(selector, text):
        get(selector).textContent = text

    put(".you", question)
    g = res["guide"]
    gap = bool(g) and g.get("kind") == "gap"
    if g:
        put(".a-title", g["title"])
        put(".a-plain", g["plain"])
        put(".a-why", g["why"])
        if gap:
            put(".h-plain", "Short answer")
            put(".h-why", "Where to look")
        if g.get("kind") == "rule":
            put(".h-why", "Why the rule exists")
    else:
        get(".h-plain").remove()
        get(".h-why").remove()
        if res.get("missing"):
            put(".a-title", "There is no amendment with that number")
            put(".a-plain", "The Constitution has 27 amendments. Try asking about one of those, or describe the right you have in mind.")
            put(".a-why", "")
        elif res["confidence"] == "clear":
            c = res["results"][0]["chunk"]
            put(".a-title", f"{c['doc_short']}, {c['provision']}")
            put(".a-plain", "This site has no plain-English explainer for this part, so here is the official text itself.")
            put(".a-why", "")
        else:
            put(".a-title", "No clear match in these documents")
            put(".a-plain", "This question does not clearly match anything in the five documents searched here. It may be covered by a state or local law, a newer federal law or a court decision instead.")
            put(".a-why", "Try asking about the right itself in different words. For your own situation, ask a lawyer or a legal aid office.")
    if g and g.get("now"):
        put(".a-now", g["now"])
    else:
        get(".h-now").remove()
        get(".a-now").remove()

    warn = get(".a-warn")
    if res.get("keyword_only"):
        warn.textContent = ("Heads up: the full search could not load, so this answer only matched words, not meaning. It may be about something else."
                            if state.embed_failed else "Quick word match for now. This answer will update by itself when the full search finishes loading.")
    elif g and res["confidence"] == "maybe":
        warn.textContent = "Heads up: this is the closest match in these documents, but your question may be about something they do not cover, such as a state or local law or a court decision. Check the quoted text, and ask a lawyer or legal aid office about your situation."
    else:
        warn.remove()

    main = get(".cites:not(.more-cites)")
    more = get(".more-cites")
    # Passages count as the source of an answer only when the answer is about them.
    # Otherwise they stay folded away as "closest passages".
    sourced = 2 if (res["confidence"] == "clear" and not g) or (g and (not gap or g["keys"])) else 0
    for i, result in enumerate(res["results"]):
        (main if i < sourced else more).append(cite_item(result, i + 1))
    if gap and sourced:
        put(".h-cites", "Closest text in these documents")
    if not sourced:
        get(".h-cites").remove()
        main.remove()
        put(".more summary", "Show the closest passages anyway (they may not be related)")
    if len(res["results"]) <= sourced:
        get(".more").remove()
    if replaces:
        replaces.replaceWith(answer)
    else:
        log.append(answer)
        answer.scrollIntoView(options(behavior="smooth", block="start"))
    return answer


# ---------------------------------------------------------------- optional Claude answer

async def ask_claude(body):
    headers = js.Object.new()
    setattr(headers, "content-type", "application/json")
    setattr(headers, "x-api-key", state.session_key)
    setattr(headers, "anthropic-version", "2023-06-01")
    setattr(headers, "anthropic-beta", "server-side-fallback-2026-07-01")
    setattr(headers, "anthropic-dangerous-direct-browser-access", "true")  # the visitor's own key, sent from their own browser
    res = await js.fetch(ANTHROPIC_API, options(method="POST", headers=headers, body=json.dumps(body)))
    try:
        data = json.loads(await res.text())
    except ValueError:
        data = None
    if not res.ok:
        error = data.get("error") if isinstance(data, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        raise RuntimeError(f"{res.status} {message or 'request failed'}")
    return data


SYSTEM = ("You answer questions about rights and laws in the United States for the know.your.rights. website. "
          "Use only the numbered source passages and the site explainer you are given. In plain language, explain (1) what the right or rule is, "
          "(2) why it exists, and (3) exactly where it comes from, citing passages like [1] with their document, article or section, and page. "
          "If the passages do not answer the question, say so plainly. If a note says the text has changed since, say that too. Keep it under 200 words. You are not giving legal advice; "
          "suggest a lawyer or legal aid office for a personal situation.")


async def claude_answer(question, res, answer):
    if not state.session_key:
        return
    box = answer.querySelector(".ai")
    out = answer.querySelector(".ai-text")
    box.hidden = False
    out.textContent = "Writing an answer from these passages..."
    passages = []
    for i, result in enumerate(res["results"]):
        c = result["chunk"]
        note = note_for(c)
        extra = f"\n(Site note, not official text: {note})" if note else ""
        passages.append(f"[{i + 1}] {c['doc_title']} | {c['provision']} | {page_text(c)} | {c['url']}\n{c['text']}{extra}")
    sources = "\n\n".join(passages)
    g = res["guide"]
    explainer = ""
    if g:
        fit = "matching this question" if res["confidence"] == "clear" else "which may or may not fit this question"
        now = "What has changed since: " + g["now"] if g.get("now") else None
        parts = [p for p in (g["title"], g["plain"], g["why"], now) if p]
        explainer = f"Site explainer, {fit} (background, not official text):\n" + "\n".join(parts)
    try:
        msg = await ask_claude({
            "model": "claude-opus-5-5",
            "max_tokens": 2000,
            "fallbacks": "default",
            "output_config": {"effort": "low"},
            "system": SYSTEM,
            "messages": [{"role": "user", "content": f"Question: {question}\n\nSource passages:\n{sources}\n\n{explainer}"}],
        })
        if msg.get("stop_reason") == "refusal":
            out.textContent = "Claude declined to answer this one. The passages below are still the official text."
            return
        out.textContent = "\n".join([b["text"] for b in msg["content"] if b["type"] == "text"]).strip()
    except Exception as error:
        out.textContent = f"Could not get an answer from Claude ({error}). The passages below are still the official text."


# ---------------------------------------------------------------- wiring

async def ask(question):
    question = question.strip()
    if not question:
        return
    find("#q").value = ""
    if not state.store:
        set_status("Still loading the documents. Your answer will appear in a moment...")
    await store_done.wait()
    if not state.loaded:
        return
    await finish(question)


async def finish(question, answer=None):
    """Answer a question, or redo an earlier keyword-only answer in place."""
    if not answer:
        set_status("Searching...")
    qv = None
    try:
        qv = await embed_question(question)
    except Exception as error:
        js.console.warn("could not embed the question, using keyword search", str(error))
        state.embed_failed = True
    res = retrieve.search(qv, question, state.store, k=6)
    res["keyword_only"] = not qv
    shown = render_answer(question, res, answer)
    if qv:
        state.embed_failed = False
        set_status("Ready.")
    else:
        set_status("Keyword search only." if state.embed_failed else "Answered with keyword search while the meaning-based model finishes loading.")
    # Wait for the full search before spending the visitor's API credit.
    if qv or state.embed_failed:
        await claude_answer(question, res, shown)
    else:
        waiting.append((question, shown))


def init_settings():
    panel = find("#settings")
    button = find("#settings-btn")
    key_input = find("#api-key")
    status = find("#key-status")
    status.textContent = "Claude answers are off."

    def toggle(event):
        panel.hidden = not panel.hidden
        button.setAttribute("aria-expanded", "false" if panel.hidden else "true")

    def save(event):
        state.session_key = key_input.value.strip()
        status.textContent = "Claude answers are on until you close or reload this page." if state.session_key else "Claude answers are off."

    def clear(event):
        state.session_key = ""
        key_input.value = ""
        status.textContent = "Key forgotten. Claude answers are off."

    button.addEventListener("click", toggle)
    find("#save-key").addEventListener("click", save)
    find("#clear-key").addEventListener("click", clear)


def chip(question):
    button = element("button", question, "chip")
    button.type = "button"
    button.addEventListener("click", lambda event: start(ask(question)))
    return button


def init_chips():
    box = find("#chips")
    for question in EXAMPLES:
        box.append(chip(question))


def submitted(event):
    event.preventDefault()
    start(ask(find("#q").value))


async def begin():
    try:
        await load_store()
        state.loaded = True
        set_status("Loading the meaning-based search model (about 34 MB, only the first time)... You can already ask: keyword search works now.")
        start(load_model())
    except Exception as error:
        set_status("Could not load the search index. Please refresh the page.")
        js.console.error(str(error))
    store_done.set()


# Earlier versions could save the key in the browser. Delete any saved copy.
js.attempt(js.localStorage, "removeItem", KEY_STORE)

find("#ask").addEventListener("submit", submitted)
init_settings()
init_chips()
start(begin())
