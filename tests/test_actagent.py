import json

import pytest

from actagent.act import Act, normalise_id, parse
from actagent.agent import ComplianceAgent, legal_basis_units
from actagent.baselines import prompt_categories, prompt_only
from actagent.evaluate import norm_ref, run, score
from actagent.llm import ModelReply, QuotaExhausted, ScriptedModel, ToolCall, reply
from actagent.obligations import for_category

# A miniature Regulation with the same layout as the Official Journal text
PAGES = [
    "(1) The purpose of this Regulation is to improve the functioning of the internal market.\n"
    "(2) Credit scoring determines access to financial resources; fraud detection is excluded.\n"
    "HAVE ADOPTED THIS REGULATION:\nOJ L, 12.7.2024 EN\nELI: http://data.europa.eu/eli/reg/2024/1689/oj 1/3",
    "Article 1\nSubject matter\n1. This Regulation lays down rules, see Article 5 below.\n"
    "Article 2\nScope\n1. This Regulation applies to providers.\n"
    "Article 3\nDefinitions\n1. 'AI system' means a machine-based system.\n"
    "Article 4\nAI literacy\nProviders and deployers shall ensure AI literacy of their staff.\n"
    "Article 5\nProhibited AI practices\n1. The following AI practices shall be prohibited:\n"
    "(a) subliminal techniques that distort behaviour;\n(b) exploiting vulnerabilities of a person;\n"
    "(f) never matched because the sequence breaks\n2. Real-time remote biometric identification is restricted.\n"
    "EN OJ L, 12.7.2024\n2/3",
    "Article 6\nClassification rules for high-risk AI systems\n1. Systems in Annex III are high-risk.\n"
    "ANNEX III\nHigh-risk AI systems referred to in Article 6(2)\n"
    "1. Biometrics:\n(a) remote biometric identification systems.\n"
    "2. Critical infrastructure: safety components of critical digital infrastructure.\n"
    "3. Access to essential private services:\n(a) public assistance benefits;\n"
    "(b) AI systems intended to be used to evaluate the creditworthiness of natural persons or establish their credit score, "
    "with the exception of AI systems used for detecting financial fraud;\n",
]


@pytest.fixture
def act():
    return Act(parse(PAGES))


def test_parse_structure(act):
    ids = list(act.units)
    assert ids[:2] == ["Recital 1", "Recital 2"]
    assert [i for i in ids if i.startswith("Article")] == [f"Article {n}" for n in range(1, 7)]
    assert {"Annex III", "Annex III 1", "Annex III 2", "Annex III 3"} <= set(ids)
    assert act.units["Article 5"].title == "Prohibited AI practices"
    assert act.units["Annex III 3"].page == 3
    assert "OJ L" not in act.units["Article 5"].text and "2/3" not in act.units["Article 5"].text


def test_chunks_and_reads(act):
    chunk_ids = {c.id for c in act.chunks}
    assert {"Article 5(1)(a)", "Article 5(1)(b)", "Article 5(2)", "Annex III 3(b)"} <= chunk_ids
    assert "creditworthiness" in act.read("Annex III, point 3(b)").text
    assert act.read("Art. 5(1)(b)").text.startswith("1. The following")  # point keeps its lead-in
    assert "Real-time" in act.read("Article 5(2)").text
    assert "(a) subliminal" in act.read("Article 5(1)").text and "(b) exploiting" in act.read("Article 5(1)").text
    assert act.read("Recital 2").text.startswith("Credit scoring")
    assert act.read("Article 99") is None and act.read("nonsense") is None


def test_normalise_id():
    assert normalise_id("Art. 26(6)") == ("Article 26", "(6)")
    assert normalise_id("Article 5 (1) (f)") == ("Article 5", "(1)(f)")
    assert normalise_id("Annex III, point 4(a)") == ("Annex III 4", "(a)")
    assert normalise_id("annex iii 5") == ("Annex III 5", "")
    assert normalise_id("Recital 179") == ("Recital 179", "")
    assert normalise_id("GDPR") is None


def test_search_ranks_the_right_provision(act):
    hits = act.search("credit score creditworthiness", k=3)
    assert hits[0][0].id == "Annex III 3(b)"
    assert act.search("subliminal distort")[0][0].id == "Article 5(1)(a)"


def test_save_and_load(act, tmp_path):
    act.save(tmp_path / "idx.json")
    again = Act.load(tmp_path / "idx.json")
    assert again.read("Annex III 3(b)").text == act.read("Annex III 3(b)").text
    with pytest.raises(FileNotFoundError):
        Act.load(tmp_path / "missing.json")


def test_obligations():
    dep = {o.article for o in for_category("credit_scoring", "deployer")}
    assert {"Article 26(6)", "Article 27", "Article 86", "Article 4"} <= dep
    prov = for_category("recruitment", "provider")
    assert {o.article for o in prov} >= {"Article 9", "Article 43", "Article 49(1)", "Article 73"}
    assert all(o.applies_from == "2 August 2026" for o in prov if o.article != "Article 4")
    med = for_category("medical_device", "provider")
    assert all(o.applies_from == "2 August 2027" for o in med if o.article != "Article 4")
    assert "Article 49(1)" not in {o.article for o in med}
    assert for_category("social_scoring")[0].applies_from == "2 February 2025"
    assert [o.article for o in for_category("chatbot")] == ["Article 50(1)", "Article 4"]
    assert "Article 27" not in {o.article for o in for_category("recruitment", "deployer")}
    with pytest.raises(ValueError):
        for_category("chatbot", "importer")


def test_legal_basis_units():
    assert legal_basis_units("Annex III 4(a)") == {"Annex III 4"}
    assert legal_basis_units("Art. 5(1)(f)") == {"Article 5"}
    assert legal_basis_units("Art. 6(1) + Annex I") == {"Article 6", "Annex I"}
    assert legal_basis_units("none") == set()


def _script(*steps):
    """A scripted model that plays the given replies in order."""
    queue = list(steps)
    return ScriptedModel(lambda transcript: queue.pop(0))


SUBMIT_CREDIT = {"category": "credit_scoring", "rationale": "Scores loan applicants.", "cited": ["Annex III 3(b)"], "role": "deployer"}


def test_agent_happy_path(act):
    model = _script(
        reply("", ("search_act", {"query": "creditworthiness credit score"})),
        reply("", ("read_provision", {"ref": "Annex III 3"})),
        reply("", ("submit_assessment", SUBMIT_CREDIT)),
    )
    # The test act numbers credit scoring as Annex III 3(b); patch the category's basis to match
    import actagent.agent as ag

    real = ag.BY_KEY["credit_scoring"]
    ag.BY_KEY["credit_scoring"] = type(real)(real.key, real.tier, "Annex III 3(b)", real.reason)
    try:
        a = ComplianceAgent(model, act, ask=lambda q: "n/a").run("A bank scores loan applicants.", role="deployer")
    finally:
        ag.BY_KEY["credit_scoring"] = real
    assert a.finished and a.tier == "high" and a.category == "credit_scoring" and a.role == "deployer"
    assert a.cited[0]["page"] == 3 and a.steps == 3
    assert "Article 27" in {o.article for o in a.obligations}


def test_agent_rejects_citations_it_never_read(act):
    model = _script(
        reply("", ("submit_assessment", {"category": "manipulation", "rationale": "x", "cited": ["Article 5(1)(a)"]})),
        reply("", ("read_provision", {"ref": "Article 5(1)(a)"})),
        reply("", ("submit_assessment", {"category": "manipulation", "rationale": "x", "cited": ["Article 5(1)(a)"]})),
    )
    a = ComplianceAgent(model, act, ask=lambda q: "").run("A game with hidden audio tones.")
    assert a.finished and a.tier == "prohibited" and not a.error
    assert len(a.rejected_submissions) == 1 and "without searching or reading" in a.rejected_submissions[0]


def test_agent_requires_the_legal_basis(act):
    model = _script(
        reply("", ("read_provision", {"ref": "Recital 2"})),
        reply("", ("submit_assessment", {"category": "manipulation", "rationale": "x", "cited": ["Recital 2"]})),
        reply("", ("read_provision", {"ref": "Article 5"})),
        reply("", ("submit_assessment", {"category": "manipulation", "rationale": "x", "cited": ["Recital 2", "Article 5(1)(a)"]})),
    )
    a = ComplianceAgent(model, act, ask=lambda q: "").run("x")
    assert a.finished and "legal basis" in a.rejected_submissions[0] and not a.error


def test_agent_gives_up_on_invented_categories(act):
    bad = {"category": "made_up", "rationale": "x", "cited": []}
    model = _script(*[reply("", ("submit_assessment", bad)) for _ in range(3)])
    a = ComplianceAgent(model, act, ask=lambda q: "").run("x")
    assert a.finished and not a.category and "unknown category" in a.error


def test_agent_question_limit_and_prose_nudge(act):
    asked = []
    model = _script(
        reply("", ("ask_user", {"question": "Who uses it?"})),
        reply("", ("ask_user", {"question": "Where?"})),
        reply("", ("ask_user", {"question": "Why?"})),
        reply("I think it is minimal risk."),
        reply("Still prose."),
    )
    a = ComplianceAgent(model, act, ask=lambda q: asked.append(q) or "unknown").run("x")
    assert asked == ["Who uses it?", "Where?"] and len(a.questions_asked) == 2
    assert not a.finished and "prose" in a.error


def test_minimal_category_needs_no_citation(act):
    model = _script(reply("", ("submit_assessment", {"category": "spam_filter", "rationale": "Filters spam.", "cited": []})))
    a = ComplianceAgent(model, act, ask=lambda q: "").run("A spam filter.")
    assert a.tier == "minimal" and not a.rejected_submissions


def test_baselines_parse():
    m = ScriptedModel(lambda t: ModelReply('```json\n{"risk_tier": "High", "reference": "Annex III 4(a)", "reason": "r"}\n```', []))
    p = prompt_only(m, "CV screening")
    assert p.valid and p.tier == "high" and p.reference == "Annex III 4(a)"
    m = ScriptedModel(lambda t: ModelReply('{"category": "recruitment", "reason": "r"}', []))
    p = prompt_categories(m, "CV screening")
    assert p.tier == "high" and p.reference == "Annex III 4(a)" and p.category == "recruitment"
    m = ScriptedModel(lambda t: ModelReply("I cannot answer", []))
    assert not prompt_categories(m, "x").valid and not prompt_only(m, "x").valid


def test_norm_ref():
    assert norm_ref("Art. 5(1)(c)") == norm_ref("Article 5 (1) (c)")
    assert norm_ref("Annex III, point 4(a)") == norm_ref("Annex III 4(a)")


def test_eval_resume_and_score(tmp_path):
    cases = [
        {"text": "CV screening", "tier": "high", "reference": "Annex III 4(a)", "category": "recruitment", "tricky": False},
        {"text": "spam filter", "tier": "minimal", "reference": "none", "category": "spam_filter", "tricky": True},
        {"text": "social score", "tier": "prohibited", "reference": "Art. 5(1)(c)", "category": "social_scoring", "tricky": False},
    ]
    answers = iter(['{"category": "recruitment"}', '{"category": "chatbot"}'])
    calls = {"n": 0}

    def script(t):
        calls["n"] += 1
        if calls["n"] == 3:
            raise QuotaExhausted("per day")
        return ModelReply(next(answers), [])

    out = tmp_path / "p.jsonl"
    assert not run("prompt-categories", ScriptedModel(script), None, cases, out)
    assert len(out.read_text().splitlines()) == 2
    m2 = ScriptedModel(lambda t: ModelReply('{"category": "social_scoring"}', []))
    assert run("prompt-categories", m2, None, cases, out)
    s = score(cases, [json.loads(line) for line in out.read_text().splitlines()])
    assert s["n"] == 3 and s["tier_accuracy"] == pytest.approx(0.667, abs=1e-3)
    assert s["under_classified"] == 0 and s["confusion"] == {"minimal->limited": 1}
    assert s["tricky_accuracy"] == "0/1" and s["category_accuracy"] == pytest.approx(0.667, abs=1e-3)


def test_tool_call_dataclass_roundtrip():
    c = ToolCall("1", "search_act", {"query": "x"})
    assert c.args["query"] == "x"
