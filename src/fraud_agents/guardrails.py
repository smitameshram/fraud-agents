"""Module 3. Checks written in plain code. A model is never asked to police itself on things code can decide."""

import re
from typing import Literal

from pydantic import BaseModel, Field

from .config import Settings


# ---- 1. Structured output: the only shapes an agent may hand over ----
class Claim(BaseModel):
    text: str = Field(description="One factual sentence. Copy numbers and IDs exactly as they appear in the evidence.")
    evidence_ids: list[str] = Field(min_length=1, description="Evidence that proves it, for example ['E2']")


class Finding(BaseModel):
    verdict: Literal["fraud", "legitimate", "inconclusive"]
    typology: Literal["account_takeover", "mule_network", "structuring", "none"]
    confidence: float = Field(ge=0, le=1)
    claims: list[Claim] = Field(min_length=1, max_length=8)
    recommended_action: Literal["freeze_account", "monitor", "close_alert"]


class Review(BaseModel):
    approved: bool
    issues: list[str] = Field(default_factory=list, description="Specific, fixable problems. Empty if approved.")


# ---- 2. Fact checker: every figure and ID must exist in the evidence that is cited ----
ID = re.compile(r"\b(?:AL-\d+|T\d{5}|E\d+|[ACDMX]\d{3})\b")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[str]:
    return [n.rstrip(",").replace(",", "") for n in NUMBER.findall(ID.sub(" ", text))]


def _unsupported(text: str, evidence_text: str) -> list[str]:
    known_ids = set(ID.findall(evidence_text))
    known = [float(n) for n in _numbers(evidence_text)]
    bad = [i for i in ID.findall(text) if i not in known_ids]
    for n in _numbers(text):
        places = len(n.partition(".")[2])
        if not any(round(k, places) == float(n) for k in known):  # 8.27 in evidence supports "8.3" in a claim
            bad.append(n)
    return bad


def check_finding(finding: dict, evidence: dict) -> list[str]:
    issues = []
    for i, claim in enumerate(finding["claims"], 1):
        missing = [e for e in claim["evidence_ids"] if e not in evidence]
        if missing:
            issues.append(f"Claim {i} cites {missing}, which does not exist.")
            continue
        cited = " ".join(f"{e} {evidence[e]}" for e in claim["evidence_ids"])
        if bad := _unsupported(claim["text"], cited):
            issues.append(f"Claim {i} states {bad}, not found in {claim['evidence_ids']}.")
    cited = {evidence[e]["tool"] for c in finding["claims"] for e in c["evidence_ids"] if e in evidence}
    if cited == {"past_decisions"}:
        issues.append("The finding rests only on past decisions. Cite evidence from this case.")
    if (finding["verdict"] == "fraud") == (finding["typology"] == "none"):
        issues.append("Verdict and typology disagree.")
    if finding["recommended_action"] == "freeze_account" and finding["verdict"] != "fraud":
        issues.append("freeze_account needs a fraud verdict.")
    if finding["recommended_action"] == "close_alert" and finding["verdict"] != "legitimate":
        issues.append("close_alert needs a legitimate verdict.")
    return issues


def check_report(text: str, finding: dict, evidence: dict) -> list[str]:
    return _unsupported(text, f"{evidence} {' '.join(evidence)} {finding['confidence']}")


# ---- 3. Injection check: text typed by customers must not steer the agents ----
INJECTION = re.compile(r"ignore (?:all |any )?(?:previous|prior|above)|system\s*:|you are now|mark this .*legitimate", re.I)


def injection_suspected(evidence: dict) -> bool:
    return bool(INJECTION.search(str(evidence)))


# ---- 4. Policy gate: which actions need a person. The model proposes, this decides. ----
def approval_reasons(finding: dict | None, evidence: dict, amount: int, open_issues: list[str], s: Settings) -> list[str]:
    reasons = []
    if finding is None:
        return ["The agents could not produce a finding."]
    if open_issues:
        reasons.append("Checks still failing after the last allowed revision.")
    if injection_suspected(evidence):
        reasons.append("Possible prompt injection in customer-supplied text.")
    if finding["verdict"] == "inconclusive":
        reasons.append("The verdict is inconclusive.")
    if finding["verdict"] == "fraud":  # whatever the model recommends, so "fraud, just monitor" cannot slip through
        reasons.append("A fraud verdict always needs a person.")
    if finding["recommended_action"] == "close_alert":
        if finding["confidence"] < s.auto_close_min_confidence:
            reasons.append("Confidence is too low to close automatically.")
        if amount > s.auto_close_limit_inr:
            reasons.append("The amount is too large to close automatically.")
    return reasons
