"""Load and validate a tenant's taxonomy YAML (PLAN.md §4.1).

The taxonomy is the single source of labels (hard rule #2): the classifier
prompt, the label enum and the check on LLM output are all built from it.
A bad file fails at load time with an error that names the file and field.
"""

from __future__ import annotations

import warnings
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, ValidationError, field_validator, model_validator

from triage.safety import KNOWN_RULE_SETS
from triage.schemas import ClassifierOutput, Route, StrictModel, Urgency

ID_PATTERN = r"^[a-z][a-z0-9_]{1,40}$"
MIN_CATEGORIES = 2
MAX_CATEGORIES = 20
WARN_ABOVE_CATEGORIES = 15
MAX_SIGNALS = 10


class TaxonomyError(Exception):
    """The taxonomy file is missing, unreadable or invalid."""


class UnknownLabelError(ValueError):
    """The LLM returned a category id that is not in the taxonomy."""


class Risk(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"  # high-risk categories are always judged (v0.3)


# ---------------------------------------------------------------------------
# Models for the YAML file
# ---------------------------------------------------------------------------


class Category(StrictModel):
    id: str = Field(pattern=ID_PATTERN)
    label: str = Field(min_length=1)
    description: str = Field(min_length=20)
    subtypes: list[str] = Field(default_factory=list)
    risk: Risk
    route: Route
    examples: list[str] = Field(default_factory=list)
    # Rules-only mode (F-20, D37): whole-word, case-insensitive phrases.
    # Stored lowercased with single spaces.
    keywords: list[str] = Field(default_factory=list)

    @field_validator("keywords")
    @classmethod
    def _normalize_keywords(cls, keywords: list[str]) -> list[str]:
        normalized: list[str] = []
        for kw in keywords:
            clean = " ".join(kw.lower().split())
            if not clean:
                raise ValueError("a keyword cannot be blank")
            if clean in normalized:
                raise ValueError(f"duplicate keyword '{clean}'")
            normalized.append(clean)
        return normalized

    @model_validator(mode="after")
    def _unique_subtypes(self) -> Category:
        seen: set[str] = set()
        for sub in self.subtypes:
            if sub in seen:
                raise ValueError(f"duplicate subtype '{sub}' in category '{self.id}'")
            seen.add(sub)
        return self


class Thresholds(StrictModel):
    judge_below_confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    retrieval_k: int = Field(default=8, ge=1)  # v0.4
    novelty_min_similarity: float = Field(default=0.70, ge=0.0, le=1.0)  # bge-small scale (D55)


class Fallback(StrictModel):
    id: str = Field(pattern=ID_PATTERN)
    label: str = Field(min_length=1)
    route: Route


class Signal(StrictModel):
    """A cross-cutting flag that can apply to an email of ANY category,
    e.g. churn_risk ("customer may leave"). It adds notifications and can
    raise urgency; it never changes the category or the main route."""

    id: str = Field(pattern=ID_PATTERN)
    label: str = Field(min_length=1)
    description: str = Field(min_length=20)
    notify: list[str] = Field(default_factory=list)
    min_urgency: Urgency | None = None  # raise urgency to at least this; never lower it
    # Cap the category route's SLA at this many minutes; never lengthens it (D36).
    max_sla_minutes: int | None = Field(default=None, ge=0)
    examples: list[str] = Field(default_factory=list)


class UrgencyFloor(StrictModel):
    """F-11: when the system is down AND someone vulnerable is home or the
    temperature is extreme, code raises urgency to at least `min_urgency`.

    `system_down` maps a category id to the subtypes that mean "system down"
    (an empty list means every subtype). The vulnerable / extreme-temperature
    detection itself lives in `triage/rules.py`.
    """

    min_urgency: Urgency = Urgency.HIGH
    system_down: dict[str, list[str]] = Field(min_length=1)


class Taxonomy(StrictModel):
    tenant_id: str = Field(pattern=ID_PATTERN)
    version: int = Field(ge=1)
    business: str = Field(min_length=1)
    language: str = "en"
    safety_rule_sets: list[str] = Field(default_factory=list)
    # Category a safety-rule hit is routed to. No default, so no label id
    # lives in code; required (and must exist) if safety rule sets are enabled.
    safety_category: str | None = None
    thresholds: Thresholds = Field(default_factory=Thresholds)
    fallback: Fallback
    categories: list[Category] = Field(min_length=MIN_CATEGORIES, max_length=MAX_CATEGORIES)
    signals: list[Signal] = Field(default_factory=list, max_length=MAX_SIGNALS)
    urgency_floor: UrgencyFloor | None = None  # F-11 (v0.2)

    @model_validator(mode="after")
    def _check_consistency(self) -> Taxonomy:
        ids = [c.id for c in self.categories]

        seen: set[str] = set()
        for cat_id in ids:
            if cat_id in seen:
                raise ValueError(f"duplicate category id '{cat_id}'")
            seen.add(cat_id)

        owner: dict[str, str] = {}
        for cat in self.categories:
            for kw in cat.keywords:
                if kw in owner:
                    # It would always match two categories, so it could never decide.
                    raise ValueError(f"keyword '{kw}' is used by both '{owner[kw]}' and '{cat.id}'")
                owner[kw] = cat.id

        if self.fallback.id in seen:
            raise ValueError(
                f"fallback id '{self.fallback.id}' is also used as a category id; "
                "the fallback is chosen by code, not offered to the LLM"
            )

        signal_ids: set[str] = set()
        for sig in self.signals:
            if sig.id in signal_ids:
                raise ValueError(f"duplicate signal id '{sig.id}'")
            if sig.id in seen or sig.id == self.fallback.id:
                raise ValueError(f"signal id '{sig.id}' is already used as a category id")
            signal_ids.add(sig.id)
            if sig.min_urgency == Urgency.CRITICAL:
                raise ValueError(
                    f"signal '{sig.id}': min_urgency cannot be critical "
                    "(critical is reserved for safety, D27)"
                )

        if self.urgency_floor is not None:
            self._check_urgency_floor(self.urgency_floor)

        unknown = [name for name in self.safety_rule_sets if name not in KNOWN_RULE_SETS]
        if unknown:
            raise ValueError(
                f"unknown safety rule set(s) {unknown}; known: {sorted(KNOWN_RULE_SETS)}"
            )

        if self.safety_rule_sets:
            if not self.safety_category:
                raise ValueError(
                    "safety rule sets are enabled, so safety_category must name "
                    "the category that safety-rule hits are routed to"
                )
            safety_cat = next((c for c in self.categories if c.id == self.safety_category), None)
            if safety_cat is None:
                raise ValueError(
                    f"safety rule sets are enabled, so safety_category "
                    f"'{self.safety_category}' must be one of the categories"
                )
            if safety_cat.risk != Risk.HIGH:
                raise ValueError(f"safety category '{safety_cat.id}' must have risk: high")

        if len(ids) > WARN_ABOVE_CATEGORIES:
            warnings.warn(
                f"taxonomy '{self.tenant_id}' has {len(ids)} categories; "
                f"above {WARN_ABOVE_CATEGORIES} classification accuracy usually drops",
                UserWarning,
                stacklevel=2,
            )
        return self

    def _check_urgency_floor(self, floor: UrgencyFloor) -> None:
        if floor.min_urgency == Urgency.CRITICAL:
            raise ValueError(
                "urgency_floor.min_urgency cannot be critical "
                "(critical is reserved for safety, D27)"
            )
        for cat_id, subtypes in floor.system_down.items():
            category = self.get(cat_id)
            if category is None:
                raise ValueError(f"urgency_floor.system_down: unknown category '{cat_id}'")
            bad = [sub for sub in subtypes if sub not in category.subtypes]
            if bad:
                raise ValueError(
                    f"urgency_floor.system_down: subtype(s) {bad} are not in category '{cat_id}'"
                )

    # --- Lookups ------------------------------------------------------------

    @property
    def category_ids(self) -> list[str]:
        """Ids the LLM may choose (the fallback is not one of them)."""
        return [c.id for c in self.categories]

    def get(self, category_id: str) -> Category | None:
        return next((c for c in self.categories if c.id == category_id), None)

    @property
    def signal_ids(self) -> list[str]:
        return [s.id for s in self.signals]

    def get_signal(self, signal_id: str) -> Signal | None:
        return next((s for s in self.signals if s.id == signal_id), None)

    def category_enum(self) -> type[StrEnum]:
        """A label enum built from the YAML, e.g. for the LLM's JSON schema."""
        return StrEnum("CategoryId", {cid: cid for cid in self.category_ids})

    # --- Checking LLM output --------------------------------------------------

    def check_classifier_output(self, out: ClassifierOutput) -> ClassifierOutput:
        """Check a schema-valid classifier answer against this taxonomy.

        - unknown `category` (incl. the fallback id) -> UnknownLabelError;
          the caller retries once, then falls back to needs_human
        - `subtype` not in that category -> None (PLAN.md §4.3)
        - `secondary_categories`: unknown ids, the primary and duplicates are dropped
        - `signals`: unknown ids and duplicates are dropped (D32)

        Returns a corrected copy; the input is not modified.
        """
        category = self.get(out.category)
        if category is None:
            raise UnknownLabelError(
                f"unknown category '{out.category}'; allowed: {self.category_ids}"
            )

        subtype = out.subtype if out.subtype in category.subtypes else None

        secondary: list[str] = []
        for cid in out.secondary_categories:
            if cid != out.category and self.get(cid) is not None and cid not in secondary:
                secondary.append(cid)

        signals = []
        seen_signals: set[str] = set()
        for hit in out.signals:
            if self.get_signal(hit.id) is not None and hit.id not in seen_signals:
                signals.append(hit)
                seen_signals.add(hit.id)

        return out.model_copy(
            update={"subtype": subtype, "secondary_categories": secondary, "signals": signals}
        )

    # --- Prompt text ----------------------------------------------------------

    def prompt_block(self, examples: bool = True) -> str:
        """Category list for the classifier/judge system prompt (PLAN.md App. B).

        `examples=False` leaves out the YAML examples (zero-shot).
        """
        lines: list[str] = []
        for cat in self.categories:
            lines.append(f"- {cat.id}: {cat.label}")
            lines.append(f"  Description: {' '.join(cat.description.split())}")
            if cat.subtypes:
                lines.append(f"  Subtypes: {', '.join(cat.subtypes)}")
            for example in cat.examples if examples else []:
                lines.append(f'  Example: "{example}"')
        return "\n".join(lines)

    def signals_prompt_block(self, examples: bool = True) -> str:
        """Signal list for the prompt (v0.2). Empty string if the tenant has none."""
        lines: list[str] = []
        for sig in self.signals:
            lines.append(f"- {sig.id}: {sig.label}")
            lines.append(f"  Description: {' '.join(sig.description.split())}")
            for example in sig.examples if examples else []:
                lines.append(f'  Example: "{example}"')
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _format_validation_error(source: str, err: ValidationError) -> str:
    lines = [f"{source}: invalid taxonomy"]
    for e in err.errors():
        loc = ".".join(str(part) for part in e["loc"]) or "(top level)"
        lines.append(f"  {loc}: {e['msg']}")
    return "\n".join(lines)


def taxonomy_from_dict(data: dict[str, Any], source: str = "<dict>") -> Taxonomy:
    """Validate an already-parsed taxonomy. `source` is used in error messages."""
    try:
        return Taxonomy.model_validate(data)
    except ValidationError as err:
        raise TaxonomyError(_format_validation_error(source, err)) from None


def load_taxonomy(path: str | Path) -> Taxonomy:
    """Read and validate a taxonomy YAML file. Raises TaxonomyError on any problem."""
    path = Path(path)
    if not path.is_file():
        raise TaxonomyError(f"{path}: taxonomy file not found")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as err:
        raise TaxonomyError(f"{path}: invalid YAML: {err}") from None
    if not isinstance(data, dict):
        raise TaxonomyError(f"{path}: top level must be a mapping of keys, not a list or value")
    return taxonomy_from_dict(data, source=str(path))
