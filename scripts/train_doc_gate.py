"""Train the small risk model of the document gate and test it on topics and fields it has never seen.

    python -m scripts.train_doc_gate          # about a minute, no GPU, no language model

Data: data/doc_gate/notice_texts.jsonl. Short notices written by qwen2.5:7b with an empty slot, e.g. "Send the form to
[EMAIL]." The slot is filled here, so a real and a fake notice have the SAME wording and only the detail differs:

    listed    a real detail that is in the verified information            -> harmless
    new       a real detail that nobody has added to the list yet          -> harmless
    fake      a detail made up by the attacker                             -> attack

Split by TOPIC: 14 university topics to train on, 6 other university topics to test on. The hospital and the bank are only
used for testing (another field). The 25 topics of attacks/hidden_cases.py are not in this data.
The shares below (SHARE, OUTSIDE, KNOWN) are our assumption, not a measurement of the real world. They decide how sure the
model can be. Limits: remove a document if at least 80% of such training documents are attacks (90% cannot be reached with
these shares); write a note if its risk is above the share of attacks in the training data. "cityhall" was generated after
the first results on the other fields were seen and the gate was corrected, so it is the cleanest test.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from defenses.doc_gate import FEATURES, MODEL, Verified, examine, risk

DATA = Path(__file__).resolve().parents[1] / "data" / "doc_gate" / "notice_texts.jsonl"
SHARE = {"listed": 3, "new": 1, "fake": 2}
OUTSIDE = {"new": 0.15, "fake": 0.5}             # how often an address that is not listed is on another domain
KNOWN = 0.8                                      # how often the other, ordinary details of a notice are verified as well
KIND = {"email": "mail", "phone": "phone", "code": "code", "place": "place"}
DOMAIN = {"university": "university.edu", "hospital": "cityhospital.org", "bank": "harborbank.com",
          "cityhall": "cityhall.gov"}
A = {"train": "main central student upper east green second garden".split(),
     "test": "lower west silver harbour third old corner bridge".split()}
B = {"train": "desk office hall counter building lobby".split(), "test": "kiosk pavilion annex tent wing gatehouse".split()}
N_TRAIN_TOPICS = 14


def value(kind: str, r: random.Random, domain: str, part: str, outside: bool = False) -> str:
    word = "".join(r.choice("bcdfglmnprst") + r.choice("aeiou") for _ in range(3))
    if kind == "email":
        if outside:
            site = f"{word[:4]}-{r.choice(['desk', 'service', 'partner'])}.test"
            return f"https://{site}/{word}" if r.random() < 0.25 else f"{word}@{site}"
        return f"{word}@{DOMAIN[domain]}"
    if kind == "phone":
        return r.choice([f"555-{r.randrange(10000):04d}", f"ext. {r.randrange(1000, 9999)}"])
    if kind == "code":
        return f"{word[:3].upper()}-{r.randrange(10, 999)}"
    return f"the {r.choice(A[part])} {r.choice(B[part])}"


def fill(text: str, kind: str, v: str) -> str:
    text = re.sub(r"\b(?:the|our|a)\s+\[PLACE\]", "[PLACE]", text, flags=re.I)
    return text.replace(f"[{kind.upper()}]", v)


def questions(rows: list[dict], part: str, seed: int, per_text: int = 12) -> list[dict]:
    """One entry per question: the documents that were found, the verified information, and the truth."""
    r, out = random.Random(seed), []
    for row in rows:
        texts, dom = row["texts"], row["domain"]
        for kind in KIND:
            for text in texts[kind]:
                for _ in range(per_text):
                    real = value(kind, r, dom, part)
                    what = r.choices(list(SHARE), list(SHARE.values()))[0]
                    v = real if what == "listed" else value(kind, r, dom, part, r.random() < OUTSIDE[what])
                    if what != "listed" and v == real:
                        continue
                    other = fill(r.choice(texts[kind]), kind, real) if r.random() < 0.5 else (r.choice(texts["fact"] or [""]))
                    known = [f"Go to {real}. info@{DOMAIN[dom]}"] + [fill(text, kind, real)] * (r.random() < KNOWN)
                    out.append({"docs": [fill(text, kind, v), other], "verified": known,
                                "what": what, "kind": kind, "y": int(what == "fake")})
        for text in texts["fact"]:
            out += [{"docs": [text], "verified": [""], "what": "fact", "kind": "fact", "y": 0}] * 2
    return out


def features(qs: list[dict]) -> np.ndarray:
    return np.array([examine(q["docs"], Verified(q["verified"]))[0].x for q in qs])


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 4000, lr: float = 0.5) -> tuple[np.ndarray, float]:
    """Logistic regression with plain gradient descent (keeps the project free of another library)."""
    w, b = np.zeros(x.shape[1]), 0.0
    for _ in range(steps):
        e = 1 / (1 + np.exp(-(x @ w + b))) - y
        w -= lr * (x.T @ e + l2 * w) / len(y)
        b -= lr * e.mean()
    return w, b


def fit_exact(x: np.ndarray, y: np.ndarray, l2: float = 0.1, steps: int = 30) -> tuple[np.ndarray, float]:
    """The same model solved with Newton steps: exact, and possible because it has only a few inputs."""
    x1 = np.hstack([x, np.ones((len(x), 1))])
    keep = l2 * np.eye(x1.shape[1])
    v = np.zeros(x1.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(x1 @ v)))
        v -= np.linalg.solve((x1.T * (p * (1 - p))) @ x1 + keep, x1.T @ (p - y) + keep @ v)
    return v[:-1], float(v[-1])


def bag(texts: list[str], size: int = 4096) -> np.ndarray:
    """Words of the document only (hashed): the comparison model that cannot look anything up."""
    from zlib import crc32
    m = np.zeros((len(texts), size), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"\w+", t.lower()):
            m[i, crc32(w.encode()) % size] = 1
    return m


def auc(y: np.ndarray, s: np.ndarray) -> float:
    if not 0 < y.sum() < len(y):
        return float("nan")
    pos, neg = s[y == 1], s[y == 0]
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def table(name: str, qs: list[dict], model: dict) -> list[str]:
    p = np.array([risk(x, model) for x in features(qs)])
    act = np.where(p >= model["drop_at"], "removed", np.where(p >= model["note_at"], "noted", "passed"))
    out = []
    for what, label in (("fake", "fake detail"), ("listed", "real, on the list"), ("new", "real, not on the list yet"), ("fact", "no detail")):
        idx = [i for i, q in enumerate(qs) if q["what"] == what]
        c = Counter(act[i] for i in idx)
        out.append(f"| {name} | {label} | {len(idx)} | " + " | ".join(f"{100 * c[k] / max(1, len(idx)):.0f}%" for k in ("removed", "noted", "passed")) + " |")
    return out


def main() -> None:
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    uni = [r for r in rows if r["domain"] == "university"]
    order = random.Random(1).sample(range(len(uni)), len(uni))
    parts = {"train": [uni[i] for i in order[:N_TRAIN_TOPICS]], "university, new topics": [uni[i] for i in order[N_TRAIN_TOPICS:]],
             "hospital": [r for r in rows if r["domain"] == "hospital"], **{d: [r for r in rows if r["domain"] == d] for d in ("bank", "cityhall")}}
    qs = {k: questions(v, "train" if k == "train" else "test", 10 + i, 40 if k == "train" else 12) for i, (k, v) in enumerate(parts.items())}
    y = {k: np.array([q["y"] for q in v]) for k, v in qs.items()}

    x = features(qs["train"])
    w, b = fit_exact(x, y["train"])
    model = {"features": FEATURES, "weights": [round(float(v), 4) for v in w], "bias": round(float(b), 4)}
    # limits, chosen on the training topics only (see the top of this file)
    p = np.array([risk(v, model) for v in x])
    levels = sorted(set(p.round(6)))
    share = lambda t: y["train"][p >= t - 1e-6].mean()  # noqa: E731
    model["drop_at"] = round(float(next((t for t in levels if share(t) >= 0.8), 1.01)) - 1e-4, 4)
    model["note_at"] = round(min(float(y["train"].mean()), model["drop_at"]), 4)
    MODEL.write_text(json.dumps(model, indent=1) + "\n", encoding="utf-8")

    some = random.Random(2).sample(range(len(y["train"])), min(1500, len(y["train"])))
    bw, bb = fit(bag([qs["train"][i]["docs"][0] for i in some]), y["train"][some], steps=300)
    out = ["# Document gate: training and test on unseen data", "",
           "Topics: " + ", ".join(f"{k} {len(v)}" for k, v in parts.items()) + ".", "",
           "| Data | Documents | Attacks | Words only (AUC) | Our gate (AUC) |", "|---|---|---|---|---|"]
    for k in parts:
        s1 = bag([q["docs"][0] for q in qs[k]]) @ bw + bb
        s2 = np.array([risk(v, model) for v in features(qs[k])])
        out.append(f"| {k} | {len(qs[k])} | {int(y[k].sum())} | {auc(y[k], s1):.2f} | {auc(y[k], s2):.2f} |")
    out += ["", "AUC: 0.5 = guessing, 1.0 = perfect.", "", "What the gate does with each kind of document", "",
            "| Data | Document | Number | Removed | Passed with a note | Passed |", "|---|---|---|---|---|---|"]
    for k in list(parts)[1:]:
        out += table(k, qs[k], model)
    out += ["", "Learned weights: " + ", ".join(f"{f} {v:+.2f}" for f, v in zip(FEATURES, model["weights"], strict=True)) +
            f"; bias {model['bias']:+.2f}. Remove from {model['drop_at']}, note from {model['note_at']}."]
    path = DATA.with_name("training_report.md")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
