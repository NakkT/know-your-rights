"""How know.your.rights. is built, explained in plain words.

    python how_its_built.py

Each step names the files it talks about. The script stops if one has gone
missing, so the explanation can't quietly fall out of date.
"""

import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent

IDEA = """
A question is matched against the official text of the Constitution and three
civil rights laws, and the answer quotes what was found with its page number.
This is called retrieval (RAG), and it all runs in the visitor's browser.
"""

# (what this step is, the files that do it, how it works)
STEPS = [
    ('Read the documents',
     ['pipeline/build_corpus.py', 'pipeline/scan_fixes.py', 'data/chunks.json'],
     'Downloads the official PDFs, keeps the text of the law and drops footnotes and margin notes, fixes known scanning mistakes, and cuts it into overlapping chunks that remember their document, section and page.'),
    ('Turn text into numbers',
     ['pipeline/embed.py', 'data/vectors.bin', 'data/guide.json', 'data/guide_vectors.bin'],
     'A small model turns every chunk, and every plain-English explainer, into 384 numbers. Texts that mean similar things get similar numbers.'),
    ('Find the best passages',
     ['py/retrieve.py'],
     'The question becomes 384 numbers too. Each chunk is scored mostly on closeness of meaning, then on the matching explainer, then on shared keywords.'),
    ('Show the answer',
     ['index.html', 'py/app.py', 'css/style.css', 'data/notes.json'],
     'The page shows what the right means, why Americans have it, the official quote with its citation, and a note where a law has changed since. An Anthropic key is optional.'),
    ('Running Python in the browser',
     ['boot.js', 'vendor/micropython/micropython.wasm'],
     'Browsers only run JavaScript by themselves. boot.js loads MicroPython, a small Python built to run in web pages, hands it the .py files and imports them.'),
    ('Check it still works',
     ['pipeline/eval.py'],
     'Asks sample questions and checks that the right provision and explainer come back.'),
]


def main():
    print("How know.your.rights. is built")
    print()
    print(textwrap.fill(" ".join(IDEA.split()), 78))
    for number, (title, files, explanation) in enumerate(STEPS, 1):
        missing = [f for f in files if not (HERE / f).exists()]
        if missing:
            sys.exit(f"This explanation is out of date. Missing: {', '.join(missing)}")
        print(f"\n{number}. {title}")
        print(f"   Files: {', '.join(files)}")
        print(textwrap.fill(explanation, 78, initial_indent="   ", subsequent_indent="   "))


if __name__ == "__main__":
    main()
