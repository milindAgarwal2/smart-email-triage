"""Data models passed between pipeline stages (PLAN.md §4.2-4.5).

Category ids are plain strings here on purpose: labels come from the tenant's
taxonomy YAML (hard rule #2), so they are validated against the taxonomy in
`triage/taxonomy.py`, not by a hard-coded enum. Things that are the same for
every business (urgency, sentiment, judge verdicts, ...) are enums.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Hard upper bound on raw body size accepted by the schema. The sanitizer
# trims the body further (to ~8,000 chars) before it goes into a prompt.
MAX_RAW_BODY_CHARS = 200_000
MAX_FREE_TEXT_CHARS = 1_000


# ---------------------------------------------------------------------------
# Fixed vocabularies (same for every tenant)
# ---------------------------------------------------------------------------


class Urgency(StrEnum):
    CRITICAL = "critical"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"


# The one urgency definition for every prompt that assigns urgency: the classifier
# (and so the judge's blind step) and the synthetic-data generator that writes the gold
# labels. Two separate wordings drifted apart before (PLAN.md Q5, D50, D51). Shared by every
# tenant, so it names no category ids (hard rule #2). Kept on one line.
URGENCY_GUIDE = (
    "critical = danger to people only; "
    "high = system down, an active water leak, vulnerable occupants (infant, elderly, "
    "medical, pets) in extreme heat or cold, or commercial refrigeration; "
    "normal = the default: the customer wants something done or answered, now or on a later "
    "date (book, change or cancel a visit, get a quote, fix a problem, a question about their "
    "own account, plan, order or bill), or a complaint or problem report that needs a reply; "
    "low = nothing for us to act on: praise or thanks, vendors, job seekers, general questions "
    "that only ask for information (even about their own equipment, when nothing is wrong "
    'and no visit is wanted), or ideas with no timeframe ("sometime next year"). '
    "When unsure between normal and low, choose normal."
)


class Sentiment(StrEnum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class Verdict(StrEnum):
    AGREE = "agree"
    DISAGREE = "disagree"
    UNSURE = "unsure"


class ErrorType(StrEnum):
    NONE = "none"
    WRONG_CATEGORY = "wrong_category"
    WRONG_SUBTYPE = "wrong_subtype"
    MISSED_URGENCY = "missed_urgency"
    MISSED_SAFETY = "missed_safety"
    OTHER = "other"


class DecidedBy(StrEnum):
    SAFETY_RULE = "safety_rule"
    CLASSIFIER = "classifier"
    CLASSIFIER_JUDGE = "classifier+judge"
    KEYWORDS = "keywords"  # rules-only mode, no LLM (F-20, D37)
    FALLBACK = "fallback"


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


class StrictModel(BaseModel):
    """For data produced by an LLM or by us: unknown fields are an error.

    An LLM adding fields we did not ask for is a sign it went off-script;
    the classifier treats a validation error as "retry once, then needs_human".
    """

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


class EmailIn(BaseModel):
    """An incoming email (PLAN.md §4.2).

    Extra fields are ignored rather than rejected, because upstream tools
    (n8n, mail parsers) may send more than we need.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    tenant_id: str = Field(min_length=1)
    message_id: str = Field(min_length=1)
    # "from" is a Python keyword, so the attribute is `sender`; JSON still uses "from".
    sender: str = Field(alias="from", min_length=1)
    subject: str = ""
    body: str = Field(default="", max_length=MAX_RAW_BODY_CHARS)
    received_at: datetime | None = None
    has_attachments: bool = False


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------


class ExtractedFields(StrictModel):
    """Details pulled out of the email. Every field is optional."""

    address: str | None = None
    equipment: str | None = None
    brand: str | None = None
    model_serial: str | None = None
    symptom: str | None = None
    since_when: str | None = None
    vulnerable_occupant: bool | None = None
    customer_reference: str | None = None
    preferred_time_window: str | None = None
    callback_phone: str | None = None


class SignalHit(StrictModel):
    """A cross-cutting signal the classifier found (e.g. churn_risk), with a quote."""

    id: str = Field(min_length=1)
    evidence: str = Field(default="", max_length=MAX_FREE_TEXT_CHARS)


class ClassifierOutput(StrictModel):
    """The classifier LLM's answer (PLAN.md §4.3).

    Checked here: types, ranges, fixed vocabularies, no extra fields.
    Checked later against the taxonomy: `category` is a known id, `subtype`
    belongs to that category, `secondary_categories` and `signals` are known ids.
    """

    category: str = Field(min_length=1)
    subtype: str | None = None
    secondary_categories: list[str] = Field(default_factory=list)
    urgency: Urgency
    sentiment: Sentiment
    # Self-reported by the model; calibrated in eval, never trusted blindly.
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=MAX_FREE_TEXT_CHARS)
    evidence: str = Field(default="", max_length=MAX_FREE_TEXT_CHARS)
    extracted: ExtractedFields = Field(default_factory=ExtractedFields)
    # Checked against the taxonomy's signal ids; unknown ones are dropped (D32).
    signals: list[SignalHit] = Field(default_factory=list)
    injection_suspected: bool = False


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------


class JudgeOutput(StrictModel):
    """The judge LLM's verdict (PLAN.md §4.4)."""

    judge_category: str = Field(min_length=1)
    judge_urgency: Urgency | None = None  # the judge's urgency (D45)
    verdict: Verdict
    error_type: ErrorType = ErrorType.NONE
    evidence: str = Field(default="", max_length=MAX_FREE_TEXT_CHARS)
    explanation: str = Field(default="", max_length=MAX_FREE_TEXT_CHARS)


# ---------------------------------------------------------------------------
# Decision (final output)
# ---------------------------------------------------------------------------


class Route(StrictModel):
    assign_to: str = Field(min_length=1)
    sla_minutes: int = Field(ge=0)
    notify: list[str] = Field(default_factory=list)


class JudgeSummary(StrictModel):
    ran: bool = False
    verdict: Verdict | None = None  # None when it ran but failed (then needs_human)
    triggers: list[str] = Field(default_factory=list)  # why it ran (D46)
    judge_category: str | None = None
    judge_urgency: Urgency | None = None
    error_type: ErrorType | None = None
    critiqued: bool = False
    evidence_found: bool | None = None


class RetrievalSummary(StrictModel):
    """Which past emails were shown to the classifier (v0.4, F-13, F-14)."""

    used: bool = False  # examples were looked up (False: no retriever, or it failed)
    example_ids: list[str] = Field(default_factory=list)  # most similar first
    best_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    novel: bool = False  # nothing similar enough (D55), or retrieval failed
    error: str | None = None  # why retrieval failed; the email was still classified


class ModelsUsed(StrictModel):
    classifier: str | None = None
    judge: str | None = None


class Decision(StrictModel):
    """The routing decision returned to callers (PLAN.md §4.5).

    It is a decision, not an action: n8n or an adapter carries it out.
    Free text never drives routing; only `category` + the taxonomy route do.
    """

    decision_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    message_id: str | None = None  # links the decision back to its email
    taxonomy_version: int = Field(ge=1)  # stored with every label (hard rule #5)
    category: str = Field(min_length=1)
    label: str = Field(min_length=1)
    subtype: str | None = None
    secondary_categories: list[str] = Field(default_factory=list)
    urgency: Urgency
    sentiment: Sentiment | None = None  # None when a safety rule decided without the LLM
    # The classifier's self-reported confidence; None if no model answered.
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    needs_human: bool = False
    candidates: list[str] = Field(default_factory=list)
    decided_by: DecidedBy
    safety_rule_hit: str | None = None
    route: Route
    extracted: ExtractedFields = Field(default_factory=ExtractedFields)
    signals: list[SignalHit] = Field(default_factory=list)  # F-35
    adjustments: list[str] = Field(default_factory=list)  # why code changed urgency (D34)
    injection_suspected: bool = False
    error: str | None = None  # why it fell back to needs_human
    judge: JudgeSummary = Field(default_factory=JudgeSummary)
    retrieval: RetrievalSummary = Field(default_factory=RetrievalSummary)
    models: ModelsUsed = Field(default_factory=ModelsUsed)
    latency_ms: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=0.0, ge=0.0)  # None: a model's price is unknown

    @model_validator(mode="after")
    def _safety_decisions_are_consistent(self) -> Decision:
        # A safety-rule decision must name the rule and be critical. This guards
        # against a code path that claims "safety_rule" but loses the details.
        if self.decided_by == DecidedBy.SAFETY_RULE:
            if not self.safety_rule_hit:
                raise ValueError("decided_by=safety_rule requires safety_rule_hit")
            if self.urgency != Urgency.CRITICAL:
                raise ValueError("decided_by=safety_rule requires urgency=critical")
        return self
