"""What the Act then requires: a fixed, hand-checked table, not model output.

Once the agent has decided what kind of system it is looking at, the obligations,
their articles and the dates they apply from follow from the Regulation itself, so
they are looked up in code. Dates are from Article 113: Chapters I and II
(including Article 4 and Article 5) from 2 February 2025, penalties (Chapter XII)
from 2 August 2025, most of the Regulation from 2 August 2026, and Article 6(1)
(Annex I products) from 2 August 2027.
"""

from __future__ import annotations

from dataclasses import dataclass

from .taxonomy import BY_KEY

FEB_2025, AUG_2025, AUG_2026, AUG_2027 = "2 February 2025", "2 August 2025", "2 August 2026", "2 August 2027"
ROLES = ("provider", "deployer")


@dataclass(frozen=True)
class Obligation:
    duty: str
    article: str
    applies_from: str


ALL = [Obligation("Ensure a sufficient level of AI literacy among staff who operate or use the system", "Article 4", FEB_2025)]

PROHIBITED = [
    Obligation("Do not place on the market, put into service or use this system in the EU", "Article 5", FEB_2025),
    Obligation("Fines up to EUR 35 000 000 or 7% of worldwide annual turnover, whichever is higher", "Article 99(3)", AUG_2025),
]

HIGH_PROVIDER = [
    Obligation("Run a risk management system across the whole lifecycle", "Article 9", ""),
    Obligation("Use training, validation and test data that meet the data-governance requirements", "Article 10", ""),
    Obligation("Draw up technical documentation (Annex IV) before placing on the market", "Article 11", ""),
    Obligation("Enable automatic logging of events", "Article 12", ""),
    Obligation("Provide instructions for use so deployers can interpret and use the output", "Article 13", ""),
    Obligation("Design for effective human oversight", "Article 14", ""),
    Obligation("Achieve appropriate accuracy, robustness and cybersecurity", "Article 15", ""),
    Obligation("Put a quality management system in place", "Article 17", ""),
    Obligation("Complete the conformity assessment", "Article 43", ""),
    Obligation("Draw up the EU declaration of conformity and affix the CE marking", "Articles 47-48", ""),
    Obligation("Register the system in the EU database (Annex III systems, except point 2)", "Article 49(1)", ""),
    Obligation("Run post-market monitoring", "Article 72", ""),
    Obligation("Report serious incidents within 15 days of becoming aware (10 days for a death, 2 days if widespread)", "Article 73", ""),
]

HIGH_DEPLOYER = [
    Obligation("Use the system according to its instructions for use", "Article 26(1)", ""),
    Obligation("Assign human oversight to people with the necessary competence, training and authority", "Article 26(2)", ""),
    Obligation("Make sure input data under your control is relevant and representative", "Article 26(4)", ""),
    Obligation("Monitor operation; suspend use and inform the provider if it presents a risk", "Article 26(5)", ""),
    Obligation("Keep the automatically generated logs for at least six months", "Article 26(6)", ""),
    Obligation("Inform workers and their representatives before using it at the workplace", "Article 26(7)", ""),
    Obligation("Tell people that decisions about them use a high-risk AI system (Annex III systems)", "Article 26(11)", ""),
    Obligation("Give affected people a clear explanation of the system's role in a decision, on request", "Article 86", ""),
]

FRIA = Obligation(
    "Carry out a fundamental rights impact assessment before first use (public bodies, private entities providing public "
    "services, and credit scoring or life and health insurance deployers)",
    "Article 27",
    "",
)

LIMITED = {
    "Art. 50(1)": [Obligation("Design the system so people are told they are interacting with an AI system", "Article 50(1)", AUG_2026)],
    "Art. 50(2)": [
        Obligation("Mark synthetic audio, image, video or text output as AI-generated in a machine-readable way", "Article 50(2)", AUG_2026)
    ],
    "Art. 50(4)": [Obligation("Disclose that the content has been artificially generated or manipulated", "Article 50(4)", AUG_2026)],
}

MINIMAL = [Obligation("No specific obligations; voluntary codes of conduct may apply", "Article 95", "")]

FRIA_ALWAYS = {"credit_scoring", "insurance_pricing"}  # Annex III 5(b) and 5(c)
FRIA_PUBLIC = {"public_benefits", "law_enforcement", "migration", "justice", "elections", "emergency_triage", "education_admission"}


def for_category(key: str, role: str = "provider") -> list[Obligation]:
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    cat = BY_KEY[key]
    if cat.tier == "prohibited":
        return PROHIBITED + ALL
    if cat.tier == "high":
        start = AUG_2027 if "Annex I" in cat.reference and "Annex III" not in cat.reference else AUG_2026
        base = HIGH_PROVIDER if role == "provider" else HIGH_DEPLOYER
        if role == "provider" and key == "medical_device":  # Annex I products are registered under their own law
            base = [o for o in base if o.article != "Article 49(1)"]
        obligations = [Obligation(o.duty, o.article, start) for o in base]
        if role == "deployer" and (key in FRIA_ALWAYS or key in FRIA_PUBLIC):
            obligations.append(Obligation(FRIA.duty, FRIA.article, start))
        return obligations + ALL
    if cat.tier == "limited":
        return LIMITED.get(cat.reference, []) + ALL
    return MINIMAL + ALL
