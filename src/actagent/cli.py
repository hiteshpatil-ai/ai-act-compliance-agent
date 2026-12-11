"""actagent: assess an AI system against the EU AI Act.

actagent build-index <AI Act PDF>        parse the Regulation into searchable provisions (once, no API calls)
actagent search "emotion recognition"    BM25 search over articles, annexes and recitals
actagent read "Article 26(6)"            the exact text of a provision
actagent assess "<description>"          run the agent; asks you if a fact is missing
actagent eval --system agent             score on the 60 hand-written test cases (resumable)
actagent report                          results/report.md, results/summary.json, docs/results.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .act import Act
from .config import get_settings

RESULTS = Path("results")


def _model(s):
    from .llm import Throttled, get_tool_model

    return Throttled(get_tool_model(s), s.min_interval)


def cmd_build(args) -> None:
    s = get_settings()
    act = Act.from_pdf(Path(args.pdf))
    act.save(s.act_index)
    kinds = {k: sum(u.startswith(k) for u in act.units) for k in ("Recital", "Article", "Annex")}
    print(f"parsed {kinds} into {len(act.chunks)} searchable paragraphs -> {s.act_index}")


def cmd_search(args) -> None:
    for c, score in Act.load(get_settings().act_index).search(args.query, k=args.k):
        print(f"{score:>6.2f}  {c.id:<18} p.{c.page:<4} {c.title[:50]}\n        {c.text[:160]}…")


def cmd_read(args) -> None:
    u = Act.load(get_settings().act_index).read(args.ref, max_chars=20000)
    if u is None:
        raise SystemExit(f"no provision {args.ref!r}")
    print(f"{u.id} · {u.title} · p.{u.page}\n\n{u.text}")


def cmd_assess(args) -> None:
    from .agent import ComplianceAgent

    s = get_settings()
    act = Act.load(s.act_index)

    def ask(q: str) -> str:
        print(f"\nAgent asks: {q}")
        return input("Your answer (Enter = don't know): ").strip() or "Not known."

    a = ComplianceAgent(_model(s), act, ask, max_steps=s.max_steps).run(args.description, role=args.role)
    if not a.category:
        raise SystemExit(f"No assessment: {a.error}")
    print(f"\nRisk tier:   {a.tier.upper()}  ({a.reference})")
    print(f"Category:    {a.category}")
    print(f"Role:        {a.role}")
    print(f"\nWhy: {a.rationale}")
    print("\nProvisions read and cited:")
    for c in a.cited:
        print(f"  - {c['id']}  {c['title'][:60]}  (OJ L 2024/1689, p.{c['page']})")
    print("\nObligations:")
    for o in a.obligations:
        when = f"  [from {o.applies_from}]" if o.applies_from else ""
        print(f"  [ ] {o.duty}  ({o.article}){when}")
    if a.open_questions:
        print("\nAssumed / to confirm:")
        for q in a.open_questions:
            print(f"  ? {q}")
    print(f"\n{a.steps} model steps · tools: {', '.join(a.tool_calls)} · {a.input_tokens}+{a.output_tokens} tokens")
    print("Not legal advice: check the full Regulation, Article 6(3) and the Commission's guidelines.")


def cmd_eval(args) -> None:
    from .evaluate import run

    s = get_settings()
    act = Act.load(s.act_index) if args.system == "agent" else None
    cases = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = RESULTS / f"predictions_{args.system}.jsonl"
    print(f"{args.system}: {len(cases)} cases, model {s.llm_model or s.llm_provider}", file=sys.stderr)
    finished = run(args.system, _model(s), act, cases, out, args.limit)
    if not finished and not args.limit:
        sys.exit(2)
    print(f"\nsaved to {out}; run `actagent report` for the scores")


def cmd_report(args) -> None:
    from .report import build

    md = build(Path(args.data), RESULTS, Path("data/lora_results.json"), Path("docs/results.png"))
    print(md)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="actagent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build-index")
    s.add_argument("pdf")
    s.set_defaults(fn=cmd_build)
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(fn=cmd_search)
    s = sub.add_parser("read")
    s.add_argument("ref")
    s.set_defaults(fn=cmd_read)
    s = sub.add_parser("assess")
    s.add_argument("description")
    s.add_argument("--role", choices=["provider", "deployer"], default="provider")
    s.set_defaults(fn=cmd_assess)
    s = sub.add_parser("eval")
    s.add_argument("--system", choices=["prompt-only", "prompt-categories", "agent"], required=True)
    s.add_argument("--data", default="data/test.jsonl")
    s.add_argument("--limit", type=int, default=0)
    s.set_defaults(fn=cmd_eval)
    s = sub.add_parser("report")
    s.add_argument("--data", default="data/test.jsonl")
    s.set_defaults(fn=cmd_report)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
