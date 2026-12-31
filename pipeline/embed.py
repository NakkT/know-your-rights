"""Step 2 of the know.your.rights. pipeline: embeddings + vector store.

    pip install -r requirements.txt
    python embed.py

Reads ../data/chunks.json, turns every chunk into a 384-number vector with the
open BAAI bge-small-en-v1.5 model (the same model, same settings, that the
website runs in your browser for your question), and writes the vector store:
  ../data/vectors.bin   float32 matrix, one row of 384 numbers per chunk
  ../data/index.json    model name, dimensions, chunk count, build date

The model files are kept in ./models/ and downloaded from Hugging Face the
first time.
"""

import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
MODEL = "Xenova/bge-small-en-v1.5"
DIM = 384
BATCH = 16
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def model_file(name):
    path = HERE / "models" / MODEL / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name}", file=sys.stderr)
        part = path.with_name(path.name + ".part")  # so a broken download isn't kept
        urllib.request.urlretrieve(f"https://huggingface.co/{MODEL}/resolve/main/{name}", part)
        part.replace(path)
    return str(path)


class Embedder:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(model_file("tokenizer.json"))
        self.tokenizer.enable_truncation(512)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.session = onnxruntime.InferenceSession(model_file("onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"])

    def __call__(self, texts):
        """One unit-length vector for each text."""
        encoded = self.tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        hidden = self.session.run(["last_hidden_state"], inputs)[0]
        first = hidden[:, 0]  # "cls" pooling: the first token stands for the whole text
        return (first / np.linalg.norm(first, axis=1, keepdims=True)).astype(np.float32)


def embed_all(embed, texts, label):
    rows = []
    for i in range(0, len(texts), BATCH):
        rows.append(embed(texts[i:i + BATCH]))
        print(f"\rembedded {min(i + BATCH, len(texts))}/{len(texts)} {label}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return np.concatenate(rows)


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def main(out=DATA):
    chunks, guide = read("chunks.json"), read("guide.json")
    embed = Embedder()

    # What gets embedded: the provision's name and document title give each chunk
    # context ("Amendment IV ... U.S. Constitution") on top of its own words.
    passages = [f"{c['doc_short']}. {c['provision']}. {c['text']}" for c in chunks]
    embed_all(embed, passages, "chunks").tofile(out / "vectors.bin")

    # The plain-English guide entries are embedded too. A question in everyday words
    # ("Do I have to talk to the police?") often matches the guide's wording better
    # than 18th-century legal text, and each guide entry points at the provisions it explains.
    # One vector for the entry's title + plain meaning, and one for each sample question,
    # so a question phrased like one of them matches that entry strongly.
    texts, guide_rows = [], []
    for gi, g in enumerate(guide):
        for text in [f"{g['title']}. {g['plain']}"] + g["questions"]:
            texts.append(text)
            guide_rows.append(gi)
    embed_all(embed, texts, "guide texts").tofile(out / "guide_vectors.bin")

    (out / "index.json").write_text(json.dumps({
        "model": MODEL,
        "dtype": "q8",
        "pooling": "cls",
        "normalize": True,
        "query_prefix": QUERY_PREFIX,
        "dim": DIM,
        "count": len(chunks),
        "guide_count": len(guide),
        "guide_rows": guide_rows,
        "built": datetime.now(timezone.utc).date().isoformat(),
    }, indent=2), encoding="utf-8", newline="\n")
    print(f"wrote {len(chunks)} chunk vectors and {len(guide)} guide vectors x {DIM} dims")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA)
