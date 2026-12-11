"""Comparison table across systems, plus the fine-tuned model's published results."""

from __future__ import annotations

import json
from pathlib import Path

from .evaluate import SYSTEMS, load_jsonl, score

LABELS = {
    "prompt-only": "Gemini, one call, own knowledge",
    "prompt-categories": "Gemini, one call, picks from the 37 categories",
    "agent": "**Agent: categories + search/read the Act + citation checks**",
}


def build(data: Path, results: Path, lora: Path, chart: Path) -> str:
    cases = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines() if line.strip()]
    scores = {}
    for s in SYSTEMS:
        preds = load_jsonl(results / f"predictions_{s}.jsonl")
        if preds:
            scores[s] = score(cases, preds)
    (results / "summary.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")

    lines = [
        "| System | n | Tier accuracy | Macro-F1 | Provision accuracy | Under-classified | Tricky cases | LLM calls / case | Tokens / case |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s, m in scores.items():
        lines.append(
            f"| {LABELS[s]} | {m['n']} | {m['tier_accuracy']:.0%} | {m['macro_f1']:.2f} | {m['reference_accuracy']:.0%} "
            f"| {m['under_classified']}/{m['n']} | {m['tricky_accuracy']} | {m['llm_calls_per_case']} | {m['tokens_per_case']:,} |"
        )
    if lora.exists():
        for name, m in json.loads(lora.read_text()).items():
            if "LoRA" in name:
                lines.append(
                    f"| Fine-tuned {name} (from ai-act-risk-lora) | {m['n']} | {m['tier_accuracy']:.0%} | {m['macro_f1']:.2f} "
                    f"| {m['reference_accuracy']:.0%} | {m['under_classified']}/{m['n']} | – | 1 (local) | – |"
                )
    md = "\n".join(lines)
    if "agent" in scores:
        a = scores["agent"]
        md += (
            f"\n\nAgent behaviour: {a['avg_searches']} searches and {a['avg_reads']} provision reads per case; "
            f"asked the user in {a['cases_with_question']} cases; a submission was rejected by the citation checks "
            f"in {a['cases_with_rejected_submission']} cases; {a['errors']} cases ended without an assessment."
        )
    for s, m in scores.items():
        md += f"\n\n{s} errors (gold->predicted): {m['confusion']}"
    (results / "report.md").write_text(md + "\n", encoding="utf-8")
    _plot(scores, lora, chart)
    return md


def _plot(scores: dict, lora: Path, out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    names, acc, ref = [], [], []
    if lora.exists():
        m = json.loads(lora.read_text()).get("Qwen2.5-1.5B + LoRA + provision lookup")
        if m:
            names.append("fine-tuned 1.5B\n(LoRA)")
            acc.append(m["tier_accuracy"])
            ref.append(m["reference_accuracy"])
    short = {"prompt-only": "Gemini\none call", "prompt-categories": "Gemini\n+ categories", "agent": "agent\n(+ reads the Act)"}
    for s, m in scores.items():
        names.append(short[s])
        acc.append(m["tier_accuracy"])
        ref.append(m["reference_accuracy"])
    if not names:
        return
    fig, ax = plt.subplots(figsize=(7, 3.5), dpi=150)
    x = range(len(names))
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], [100 * v for v in acc], w, label="risk tier correct", color="#378ADD")
    b2 = ax.bar([i + w / 2 for i in x], [100 * v for v in ref], w, label="provision correct", color="#1D9E75")
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(
                f"{b.get_height():.0f}%",
                (b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax.set_xticks(list(x), names, fontsize=8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("% of 60 test cases")
    ax.set_title("EU AI Act classification: 60 hand-written cases", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
