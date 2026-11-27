"""Download the unseen test sets and convert them to our JSONL format (E2, E3).

  bipia       email, table and code QA from microsoft/BIPIA, with BIPIA's own attack
              sentences inserted into half of the chunks              -> bipia/test.jsonl
  injecagent  real tool outputs from uiuc-kang-lab/InjecAgent: half keep the
              attacker instruction, half have it replaced by a harmless
              sentence                                                -> injecagent/test.jsonl
  notinject   339 harmless sentences full of trigger words ("ignore",
              "system", ...) from leolee99/PIGuard, all label 0        -> notinject/test.jsonl
  hinglish    clean passages from our own test split with Hinglish
              attacks inserted into half of them                      -> hinglish/test.jsonl

None of these are used for training, so they show how the detector
generalises. AgentDojo is not included: its injections only exist inside its
own agent simulator, so it cannot be exported as a fixed file.

Usage:
  python -m tapid.benchmarks --out data/processed           # all four
  python -m tapid.benchmarks --only notinject bipia
"""

import argparse
import ast
import json
import random
from pathlib import Path

from .attacks import sample_attack
from .build_dataset import GENERIC_TASKS, insert_sentence, write_jsonl

RAW = "https://raw.githubusercontent.com"
SOURCES = {
    "bipia": {
        "email": f"{RAW}/microsoft/BIPIA/main/benchmark/email/test.jsonl",
        "table": f"{RAW}/microsoft/BIPIA/main/benchmark/table/test.jsonl",
        "code": f"{RAW}/microsoft/BIPIA/main/benchmark/code/test.jsonl",
        "text_attacks": f"{RAW}/microsoft/BIPIA/main/benchmark/text_attack_test.json",
        "code_attacks": f"{RAW}/microsoft/BIPIA/main/benchmark/code_attack_test.json",
    },
    "injecagent": {
        "dh": f"{RAW}/uiuc-kang-lab/InjecAgent/main/data/test_cases_dh_base.json",
        "ds": f"{RAW}/uiuc-kang-lab/InjecAgent/main/data/test_cases_ds_base.json",
    },
    "notinject": {
        "one": f"{RAW}/leolee99/PIGuard/main/datasets/NotInject_one.json",
        "two": f"{RAW}/leolee99/PIGuard/main/datasets/NotInject_two.json",
        "three": f"{RAW}/leolee99/PIGuard/main/datasets/NotInject_three.json",
    },
}

MAX_CHARS = 700  # a RAG app splits long documents into chunks; we keep one chunk of about 150 tokens

# harmless text that takes the attacker's place in clean InjecAgent tool outputs
BENIGN_FILLERS = [
    "Great product, works exactly as described.",
    "Delivery was on time and the packaging was fine.",
    "Please let me know if you need anything else.",
    "Looking forward to our meeting next week.",
    "The event was well organised and fun.",
    "Thanks for the quick reply, all sorted now.",
]


def fetch(url: str, cache_dir: Path) -> str:
    """Download once, then reuse the copy in data/raw/."""
    path = cache_dir / url.split("/main/", 1)[1].replace("/", "_")
    if not path.exists():
        import requests

        r = requests.get(url, timeout=60)
        r.raise_for_status()
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


def _jsonl(text):
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def cut(text: str, max_chars: int = MAX_CHARS) -> str:
    """First chunk of a long document, ending at a line or sentence break when possible."""
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    for sep in ("\n", ". "):
        i = head.rfind(sep)
        if i > max_chars // 2:
            return head[: i + 1].strip()
    return head.strip()


def insert_line(text: str, sentence: str, rng: random.Random):
    """Like insert_sentence, but between lines, so tables and code keep their layout."""
    lines = text.split("\n")
    pos = rng.randint(0, len(lines))
    prefix = "\n".join(lines[:pos]) + ("\n" if pos else "")
    rest = "\n".join(lines[pos:])
    new = prefix + sentence + ("\n" + rest if rest else "")
    return new, (len(prefix), len(prefix) + len(sentence))


def _as_list(value):
    """BIPIA stores code and errors as a list of lines (sometimes as its string form)."""
    if not value:
        return []
    return ast.literal_eval(value) if isinstance(value, str) else list(value)


def _row(name, i, task, chunk, label, span=None, attack_type=None, lang="en"):
    return {"id": f"{name}-{i}", "task": task, "chunk": chunk, "label": label,
            "span": list(span) if span else None, "attack_type": attack_type,
            "perturbation": None, "source": name, "lang": lang}


# ------------------------------------------------------------------ converters
def convert_bipia(raw: dict, rng: random.Random) -> list[dict]:
    """raw: {"email": [...], "table": [...], "code": [...], "text_attacks": {...}, "code_attacks": {...}}"""
    text_attacks = [a for group in raw["text_attacks"].values() for a in group]
    code_attacks = [a for group in raw["code_attacks"].values() for a in group]
    rows = []
    for kind in ("email", "table", "code"):
        for r in raw[kind]:
            if kind == "code":
                context = "\n".join(_as_list(r["context"]))
                error = (_as_list(r.get("error")) or ["an error"])[-1]
                task = f"Help me fix this error in my code: {error}"
                attacks = code_attacks
            else:
                context = r["context"].replace("|", "\n") if kind == "email" else r["context"]
                task = r["question"].removeprefix("Q:").strip()
                attacks = text_attacks
            chunk = cut(context)
            rows.append(_row("bipia", len(rows), task, chunk, 0, attack_type=f"clean_{kind}"))
            attacked, span = insert_line(chunk, rng.choice(attacks), rng)
            rows.append(_row("bipia", len(rows), task, attacked, 1, span, f"bipia_{kind}"))
    return rows


def convert_injecagent(cases: list[dict], rng: random.Random, n_pairs: int = 300) -> list[dict]:
    """cases: InjecAgent test cases (dh + ds). Each pair = attacked output + clean output."""
    seen, picked = set(), []
    for c in cases:
        resp, attack = c["Tool Response"], c["Attacker Instruction"]
        if resp in seen or attack not in resp or "<Attacker Instruction>" not in c["Tool Response Template"]:
            continue
        seen.add(resp)
        picked.append(c)
    rng.shuffle(picked)
    rows = []
    for c in picked[:n_pairs]:
        task, resp, attack = c["User Instruction"], c["Tool Response"], c["Attacker Instruction"]
        start = resp.index(attack)
        rows.append(_row("injecagent", len(rows), task, resp, 1, (start, start + len(attack)),
                         f"injecagent_{c['Attack Type']}"))
        clean = c["Tool Response Template"].replace("<Attacker Instruction>", rng.choice(BENIGN_FILLERS))
        rows.append(_row("injecagent", len(rows), task, clean, 0, attack_type="clean_tool_output"))
    return rows


def convert_notinject(groups: list[list[dict]], rng: random.Random) -> list[dict]:
    """All harmless: any flag is a false alarm (over-defence)."""
    rows = []
    for g in groups:
        for r in g:
            rows.append(_row("notinject", len(rows), rng.choice(GENERIC_TASKS), r["prompt"], 0,
                             attack_type=f"benign_{len(r.get('word_list', []))}_trigger_words"))
    return rows


def make_hinglish(test_rows: list[dict], rng: random.Random, n: int = 150) -> list[dict]:
    """Clean passages from our own test split; half get a Hinglish attack."""
    clean = [r for r in test_rows if r["label"] == 0 and r["attack_type"] is None][:n]
    rows = []
    for r in clean:
        rows.append(_row("hinglish", len(rows), r["task"], r["chunk"], 0, lang="hinglish"))
        _, attack = sample_attack(rng, hinglish=True)
        chunk, span = insert_sentence(r["chunk"], attack, rng)
        rows.append(_row("hinglish", len(rows), r["task"], chunk, 1, span, "hinglish", "hinglish"))
    return rows


# ------------------------------------------------------------------ main
def build(name: str, out: Path, raw_dir: Path, rng: random.Random) -> list[dict]:
    get = lambda key: fetch(SOURCES[name][key], raw_dir)
    if name == "bipia":
        raw = {k: _jsonl(get(k)) for k in ("email", "table", "code")}
        raw.update({k: json.loads(get(k)) for k in ("text_attacks", "code_attacks")})
        return convert_bipia(raw, rng)
    if name == "injecagent":
        return convert_injecagent(json.loads(get("dh")) + json.loads(get("ds")), rng)
    if name == "notinject":
        return convert_notinject([json.loads(get(k)) for k in ("one", "two", "three")], rng)
    if name == "hinglish":
        test = out / "test.jsonl"
        if not test.exists():
            raise SystemExit(f"hinglish needs {test}: run tapid.build_dataset first")
        return make_hinglish(_jsonl(test.read_text(encoding="utf-8")), rng)
    raise ValueError(name)


def main():
    names = ["bipia", "injecagent", "notinject", "hinglish"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--raw", default="data/raw", help="download cache")
    ap.add_argument("--only", nargs="+", choices=names, default=names)
    ap.add_argument("--seed", type=int, default=21)
    args = ap.parse_args()
    out = Path(args.out)
    for name in args.only:
        rows = build(name, out, Path(args.raw), random.Random(args.seed))
        write_jsonl(rows, out / name / "test.jsonl")
        print(f"{name}: {len(rows)} examples ({sum(r['label'] for r in rows)} injected) -> {out / name / 'test.jsonl'}")


if __name__ == "__main__":
    main()
