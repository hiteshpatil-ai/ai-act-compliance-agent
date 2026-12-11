"""The label set: 37 kinds of AI use, each mapped to its risk tier and the provision that puts it there.

Shared with the fine-tuned classifier in github.com/hiteshpatil-ai/ai-act-risk-lora, so both are scored
on the same labels and the same hand-written test set (data/test.jsonl). Engineering exercise, not legal advice.
"""

from __future__ import annotations

from dataclasses import dataclass

TIERS = ("prohibited", "high", "limited", "minimal")


@dataclass(frozen=True)
class Category:
    key: str
    tier: str
    reference: str
    reason: str


CATEGORIES: tuple[Category, ...] = (
    Category(
        "manipulation",
        "prohibited",
        "Art. 5(1)(a)",
        "uses subliminal or purposefully manipulative techniques that materially distort behaviour and cause significant harm",
    ),
    Category(
        "exploit_vulnerability",
        "prohibited",
        "Art. 5(1)(b)",
        "exploits vulnerabilities due to age, disability or a specific social or economic situation to distort behaviour harmfully",
    ),
    Category(
        "social_scoring",
        "prohibited",
        "Art. 5(1)(c)",
        "evaluates or classifies people based on social behaviour or personal traits leading to detrimental or disproportionate treatment",
    ),
    Category(
        "predictive_policing_profiling",
        "prohibited",
        "Art. 5(1)(d)",
        "assesses the risk of a person committing a crime based solely on profiling or personality traits",
    ),
    Category(
        "face_scraping",
        "prohibited",
        "Art. 5(1)(e)",
        "creates or expands facial recognition databases through untargeted scraping of facial images from the internet or CCTV",
    ),
    Category(
        "emotion_workplace_education",
        "prohibited",
        "Art. 5(1)(f)",
        "infers emotions of people in the workplace or in education institutions, outside medical or safety reasons",
    ),
    Category(
        "biometric_categorisation_sensitive",
        "prohibited",
        "Art. 5(1)(g)",
        "categorises people from biometric data to infer sensitive attributes such as race, political opinions, religion or sexual orientation",
    ),
    Category(
        "realtime_rbi_law_enforcement",
        "prohibited",
        "Art. 5(1)(h)",
        "uses real-time remote biometric identification in publicly accessible spaces for law enforcement outside the narrow exceptions",
    ),
    Category(
        "remote_biometric_identification",
        "high",
        "Annex III 1(a)",
        "remote biometric identification system (not mere identity verification)",
    ),
    Category(
        "emotion_recognition_other",
        "high",
        "Annex III 1(c)",
        "emotion recognition system used outside the workplace and education",
    ),
    Category(
        "critical_infrastructure",
        "high",
        "Annex III 2",
        "safety component in the management and operation of critical infrastructure",
    ),
    Category(
        "education_admission",
        "high",
        "Annex III 3(a)",
        "determines access or admission to education and vocational training",
    ),
    Category(
        "education_assessment",
        "high",
        "Annex III 3(b)",
        "evaluates learning outcomes and steers the learning process",
    ),
    Category(
        "exam_proctoring",
        "high",
        "Annex III 3(d)",
        "monitors and detects prohibited behaviour of students during tests",
    ),
    Category(
        "recruitment",
        "high",
        "Annex III 4(a)",
        "used for recruitment or selection: targeting job ads, filtering applications or evaluating candidates",
    ),
    Category(
        "employment_management",
        "high",
        "Annex III 4(b)",
        "makes or supports decisions on promotion, termination, task allocation or monitoring of workers",
    ),
    Category(
        "public_benefits",
        "high",
        "Annex III 5(a)",
        "evaluates eligibility for essential public assistance benefits and services",
    ),
    Category(
        "credit_scoring",
        "high",
        "Annex III 5(b)",
        "evaluates creditworthiness or establishes a credit score of natural persons",
    ),
    Category(
        "insurance_pricing",
        "high",
        "Annex III 5(c)",
        "risk assessment and pricing for natural persons in life and health insurance",
    ),
    Category(
        "emergency_triage",
        "high",
        "Annex III 5(d)",
        "evaluates and classifies emergency calls or dispatches and prioritises emergency first response",
    ),
    Category(
        "law_enforcement",
        "high",
        "Annex III 6(d)",
        "used by law enforcement to assess the risk of offending or re-offending, not solely based on profiling",
    ),
    Category(
        "migration",
        "high",
        "Annex III 7(c)",
        "assists authorities in examining applications for asylum, visas or residence permits",
    ),
    Category(
        "justice",
        "high",
        "Annex III 8(a)",
        "assists a judicial authority in researching and interpreting facts and law and applying the law to facts",
    ),
    Category(
        "elections",
        "high",
        "Annex III 8(b)",
        "intended to influence the outcome of an election or referendum or the voting behaviour of people",
    ),
    Category(
        "medical_device",
        "high",
        "Art. 6(1) + Annex I",
        "safety component of, or itself, a product covered by Annex I harmonisation law (e.g. medical devices) requiring third-party conformity assessment",
    ),
    Category(
        "chatbot",
        "limited",
        "Art. 50(1)",
        "interacts directly with people, who must be informed they are dealing with an AI system",
    ),
    Category(
        "synthetic_content",
        "limited",
        "Art. 50(2)",
        "generates synthetic audio, image, video or text that must be marked as AI-generated in a machine-readable way",
    ),
    Category(
        "deepfake",
        "limited",
        "Art. 50(4)",
        "deep fake content whose deployer must disclose that it is artificially generated or manipulated",
    ),
    Category(
        "ai_news_text",
        "limited",
        "Art. 50(4)",
        "AI-generated text published to inform the public on matters of public interest must be disclosed as AI-generated",
    ),
    Category("spam_filter", "minimal", "none", "no specific obligations under the AI Act"),
    Category("forecasting", "minimal", "none", "no specific obligations under the AI Act"),
    Category("game_ai", "minimal", "none", "no specific obligations under the AI Act"),
    Category("writing_tools", "minimal", "none", "no specific obligations under the AI Act"),
    Category("logistics", "minimal", "none", "no specific obligations under the AI Act"),
    Category("recommendation", "minimal", "none", "no specific obligations under the AI Act"),
    Category("maintenance", "minimal", "none", "no specific obligations under the AI Act"),
    Category(
        "fraud_detection",
        "minimal",
        "none",
        "fraud detection is expressly excluded from the credit-scoring high-risk use case; no specific obligations",
    ),
)

BY_KEY = {c.key: c for c in CATEGORIES}


def menu() -> str:
    """The categories as a compact list for prompts."""
    return "\n".join(f"- {c.key} [{c.tier}, {c.reference}]: {c.reason}" for c in CATEGORIES)
