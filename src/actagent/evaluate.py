"""Score the agent and the single-call baselines on the 60 hand-written test cases.

Predictions are appended to results/predictions_<system>.jsonl as they arrive, so a
run stopped by a quota limit resumes where it stopped.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .agent import ComplianceAgent
from .baselines import prompt_categories, prompt_only
from .llm import QuotaExhausted
from .taxonomy import TIERS

SYSTEMS = ("prompt-only", "prompt-categories", "agent")
EVAL_USER_ANSWER = "Not stated. Decide from the description and list what you assumed under open_questions."


def norm_ref(ref: str | None) -> str:
    """'Art. 5(1)(c)' == 'Article 5 (1) (c)'; 'Annex III, point 4(a)' == 'Annex III 4(a)'. Same rule as the LoRA project."""
    if not ref:
        return ""
    r = str(ref).lower().replace("article", "art").replace("point", "").replace("and", "+")
    return re.sub(r"[\s.,]", "", r)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def predict(system: str, model, act, case: dict) -> dict:
    t0 = time.perf_counter()
    if system == "agent":
        agent = ComplianceAgent(model, act, ask=lambda q: EVAL_USER_ANSWER)
        a = agent.run(case["text"])
        rec = {
            "tier": a.tier,
            "reference": a.reference,
            "category": a.category,
            "valid": a.finished and bool(a.category),
            "steps": a.steps,
            "tool_calls": a.tool_calls,
            "questions": a.questions_asked,
            "rejected": a.rejected_submissions,
            "cited": [c["id"] for c in a.cited],
            "rationale": a.rationale,
            "open_questions": a.open_questions,
            "error": a.error,
            "input_tokens": a.input_tokens,
            "output_tokens": a.output_tokens,
        }
    else:
        p = (prompt_only if system == "prompt-only" else prompt_categories)(model, case["text"])
        rec = asdict(p) | {"steps": 1}
    rec["seconds"] = round(time.perf_counter() - t0, 2)
    return rec


def run(system: str, model, act, cases: list[dict], out: Path, limit: int = 0) -> bool:
    """Predict every case not yet in `out`. Returns True when all cases are done."""
    done = {r["i"] for r in load_jsonl(out)}
    todo = [i for i in range(len(cases)) if i not in done]
    if limit:
        todo = todo[:limit]
    if done:
        print(f"resuming {system}: {len(done)} done, {len(todo)} to go", file=sys.stderr)
    out.parent.mkdir(parents=True, exist_ok=True)
    for i in todo:
        try:
            rec = predict(system, model, act, cases[i])
        except QuotaExhausted as exc:
            print(
                f"\nStopped: daily API quota reached ({str(exc)[:120]}).\nRun the same command later; finished cases are kept.",
                file=sys.stderr,
            )
            return False
        rec["i"] = i
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        ok = "ok " if rec["tier"] == cases[i]["tier"] else "MISS"
        print(
            f"  [{len(done) + todo.index(i) + 1:>2}/{len(cases)}] {ok} gold {cases[i]['tier']:<10} got {rec['tier'] or '-':<10} {rec.get('category', '')}",
            file=sys.stderr,
        )
    return len(load_jsonl(out)) >= len(cases)


def score(cases: list[dict], preds: list[dict]) -> dict:
    by_i = {p["i"]: p for p in preds}
    pairs = [(cases[i], by_i[i]) for i in range(len(cases)) if i in by_i]
    n = len(pairs)
    order = {t: k for k, t in enumerate(TIERS)}
    per_tier = {}
    for t in TIERS:
        tp = sum(p["tier"] == t and g["tier"] == t for g, p in pairs)
        fp = sum(p["tier"] == t and g["tier"] != t for g, p in pairs)
        fn = sum(p["tier"] != t and g["tier"] == t for g, p in pairs)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per_tier[t] = round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0
    out = {
        "n": n,
        "valid": round(sum(bool(p["valid"]) for _, p in pairs) / n, 3) if n else 0,
        "tier_accuracy": round(sum(p["tier"] == g["tier"] for g, p in pairs) / n, 3) if n else 0,
        "reference_accuracy": round(sum(norm_ref(p["reference"]) == norm_ref(g["reference"]) for g, p in pairs) / n, 3) if n else 0,
        "category_accuracy": round(sum(p.get("category") == g["category"] for g, p in pairs) / n, 3) if n else 0,
        "macro_f1": round(sum(per_tier.values()) / len(TIERS), 3),
        "per_tier_f1": per_tier,
        "under_classified": sum(bool(p["tier"]) and order[p["tier"]] > order[g["tier"]] for g, p in pairs),
        "tricky_accuracy": _acc([(g, p) for g, p in pairs if g.get("tricky")]),
        "confusion": dict(Counter(f"{g['tier']}->{p['tier'] or 'invalid'}" for g, p in pairs if g["tier"] != p["tier"]).most_common()),
        "llm_calls_per_case": round(sum(p.get("steps", 1) for _, p in pairs) / n, 2) if n else 0,
        "tokens_per_case": round(sum(p.get("input_tokens", 0) + p.get("output_tokens", 0) for _, p in pairs) / n) if n else 0,
    }
    agentic = [p for _, p in pairs if "tool_calls" in p]
    if agentic:
        out |= {
            "avg_reads": round(sum(p["tool_calls"].count("read_provision") for p in agentic) / len(agentic), 2),
            "avg_searches": round(sum(p["tool_calls"].count("search_act") for p in agentic) / len(agentic), 2),
            "cases_with_question": sum(bool(p["questions"]) for p in agentic),
            "cases_with_rejected_submission": sum(bool(p["rejected"]) for p in agentic),
            "errors": sum(bool(p["error"]) and not p["valid"] for p in agentic),
        }
    return out


def _acc(pairs: list[tuple[dict, dict]]) -> str:
    return f"{sum(p['tier'] == g['tier'] for g, p in pairs)}/{len(pairs)}"
