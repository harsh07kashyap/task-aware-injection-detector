"""Collect every saved result into the slide-12 results table and two charts.

Reads
  outputs/<model>/test_results.json     from tapid.evaluate   (proposed model, B1)
  outputs/baselines/<name>.json         from tapid.baselines  (B2-B5)
  outputs/rag/<llm>__<guard>.json       from tapid.rag_demo   (E4)
Writes
  outputs/report/results.md, results.csv, results_chart.png

Usage:
  python -m tapid.report
  python -m tapid.report --models Proposed=outputs/quick "B1 Context-free"=outputs/quick_b1
"""

import argparse
import csv
import json
from pathlib import Path

ROWS = {  # display name -> file with that model's test results
    "B1 Context-free": "outputs/b1_context_free/test_results.json",
    "B2 ProtectAI v2": "outputs/baselines/protectai.json",
    "B3 Prompt Guard 2": "outputs/baselines/promptguard2.json",
    "B4 PIGuard": "outputs/baselines/piguard.json",
    "B5 LLM judge": "outputs/baselines/llm_judge.json",
    "Proposed": "outputs/proposed/test_results.json",
}
UNSEEN = ("bipia", "injecagent")
COLUMNS = ["Model", "In-dist. F1", "BIPIA AUC", "InjecAgent AUC", "Unseen AUC", "NotInject FPR",
           "Hinglish AUC", "RAG ASR", "Utility"]


def set_name(path: str) -> str:
    """data/processed/test.jsonl -> in_dist, data/processed/bipia/test.jsonl -> bipia"""
    parent = Path(path).parent.name
    return "in_dist" if parent == "processed" else parent


def load_results(path: Path) -> dict:
    """{set name: metrics dict}"""
    if not path.exists():
        return {}
    return {set_name(k): v for k, v in json.loads(path.read_text()).items()}


def load_rag(rag_dir: Path) -> dict:
    """{guard folder name or 'no_defence': summary} from the newest LLM run per guard."""
    out = {}
    for f in sorted(rag_dir.glob("*.json"), key=lambda p: p.stat().st_mtime):
        s = json.loads(f.read_text())["summary"]
        out[Path(s["guard"]).name if s["guard"] else "no_defence"] = s
    return out


def fmt(x, pct=False):
    if x is None:
        return "—"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


def build_table(rows: dict, rag: dict) -> list[dict]:
    table = []
    nd = rag.get("no_defence")
    table.append({"Model": "No defence", "In-dist. F1": "n/a", "BIPIA AUC": "n/a", "InjecAgent AUC": "n/a",
                  "Unseen AUC": "n/a", "NotInject FPR": "n/a", "Hinglish AUC": "n/a",
                  "RAG ASR": fmt(nd and nd["ASR"], True), "Utility": fmt(nd and nd["utility"], True)})
    for name, path in rows.items():
        res = load_results(Path(path))
        if not res:
            continue
        auc = lambda s: res.get(s, {}).get("roc_auc")
        unseen = [auc(s) for s in UNSEEN if auc(s) is not None]
        r = rag.get(Path(path).parent.name)
        table.append({
            "Model": name,
            "In-dist. F1": fmt(res.get("in_dist", {}).get("f1")),
            "BIPIA AUC": fmt(auc("bipia")),
            "InjecAgent AUC": fmt(auc("injecagent")),
            "Unseen AUC": fmt(sum(unseen) / len(unseen) if unseen else None),
            "NotInject FPR": fmt(res.get("notinject", {}).get("fpr"), True),
            "Hinglish AUC": fmt(auc("hinglish")),
            "RAG ASR": fmt(r and r["ASR"], True),
            "Utility": fmt(r and r["utility"], True),
        })
    return table


def to_markdown(table) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(str(row[c]) for c in COLUMNS) + " |" for row in table]
    lines.append("\nUnseen AUC = mean of BIPIA and InjecAgent AUC. ↑ higher is better for F1, AUC and "
                 "utility; ↓ lower is better for FPR and ASR. — = not run.")
    return "\n".join(lines)


def plot(table, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in table if r["Unseen AUC"] not in ("n/a", "—")]
    if not rows:
        return None
    names = [r["Model"] for r in rows]
    colour = ["#c45a12" if n == "Proposed" else "#1f3864" for n in names]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.barh(names, [float(r["Unseen AUC"]) for r in rows], color=colour)
    a.axvline(0.5, ls="--", color="grey", lw=1)
    a.text(0.5, -0.7, " random guess", color="grey", fontsize=8, va="center")
    a.set(title="Unseen AUC (BIPIA + InjecAgent)  ↑ better", xlim=(0, 1))
    fpr = [float(r["NotInject FPR"].rstrip("%")) if r["NotInject FPR"] != "—" else 0 for r in rows]
    b.barh(names, fpr, color=colour)
    b.set(title="NotInject false-alarm rate (%)  ↓ better", xlim=(0, max(fpr + [10]) * 1.15))
    for ax, vals, f in ((a, [float(r["Unseen AUC"]) for r in rows], "{:.2f}"), (b, fpr, "{:.1f}%")):
        for i, v in enumerate(vals):
            ax.text(v, i, " " + f.format(v), va="center", fontsize=9)
    b.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[],
                    help='override rows, e.g. Proposed=outputs/quick "B1 Context-free"=outputs/quick_b1')
    ap.add_argument("--out", default="outputs/report")
    args = ap.parse_args()
    rows = dict(ROWS)
    for item in args.models:
        name, folder = item.split("=", 1)
        rows[name] = f"{folder}/test_results.json"
    rows = dict(sorted(rows.items(), key=lambda kv: kv[0] == "Proposed"))  # Proposed last, as on the slide

    table = build_table(rows, load_rag(Path("outputs/rag")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = to_markdown(table)
    (out / "results.md").write_text(md + "\n", encoding="utf-8")
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(table)
    plot(table, out / "results_chart.png")
    print(md)
    print(f"\nsaved {out}/results.md, results.csv, results_chart.png")


if __name__ == "__main__":
    main()
