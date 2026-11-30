"""Rules-only mode: pick a category from keywords, with no LLM and no API key
(PLAN.md §4.10; F-20, D37).

    result = keyword_classify(email, taxonomy)
    result.category    # set only when exactly one category matched
    result.matches     # {category id: [keywords found]}, in taxonomy order
    result.candidates  # the matched category ids
    result.error       # why it needs a human; None when it decided

The keywords come from each category's `keywords:` list in the taxonomy YAML
(hard rule #2). A keyword matches as whole words, in any case, with any run of
spaces or newlines between its words: "no heat" matches "No\\n heat" but "bill"
does not match "billboard".

Keywords find the *topic* of an email, not what the customer wants, so the
rule is deliberately cautious: exactly one category matching decides; no
match or several matches -> needs_human (the reviewer sees the candidates).

Safety is not handled here: the safety rules in code run before this
(hard rule #1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from triage.sanitize import sanitize
from triage.schemas import EmailIn
from triage.taxonomy import Taxonomy

RULES_ONLY_MODEL = "rules_only"  # recorded as the "model" in decisions


@dataclass(frozen=True)
class KeywordResult:
    category: str | None  # None means needs_human
    matches: dict[str, list[str]] = field(default_factory=dict)
    error: str | None = None  # why it needs a human; None when it decided

    @property
    def candidates(self) -> list[str]:
        return list(self.matches)


@lru_cache(maxsize=1024)
def _pattern(keyword: str) -> re.Pattern[str]:
    # Keywords are already lowercased with single spaces (taxonomy loader).
    # (?<!\w) and (?!\w) are "not inside a longer word"; \s+ joins the words.
    words = r"\s+".join(re.escape(word) for word in keyword.split(" "))
    return re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE)


def find_matches(text: str, taxonomy: Taxonomy) -> dict[str, list[str]]:
    """Every category with at least one keyword in `text`, and the keywords found."""
    matches: dict[str, list[str]] = {}
    for category in taxonomy.categories:
        found = [kw for kw in category.keywords if _pattern(kw).search(text)]
        if found:
            matches[category.id] = found
    return matches


def keyword_classify(email: EmailIn, taxonomy: Taxonomy) -> KeywordResult:
    """Pick a category from keywords. Never calls a model."""
    if email.tenant_id != taxonomy.tenant_id:
        # The caller picked the wrong taxonomy: a bug (hard rule #5).
        raise ValueError(
            f"email tenant '{email.tenant_id}' does not match taxonomy tenant "
            f"'{taxonomy.tenant_id}'"
        )

    # The same cleaned text the classifier sees: quoted replies and
    # signatures removed, so an old message in the thread does not count.
    clean = sanitize(email)
    matches = find_matches(f"{clean.subject}\n{clean.body}", taxonomy)

    if not matches:
        return KeywordResult(category=None, error="rules_only: no keyword matched")
    if len(matches) > 1:
        return KeywordResult(
            category=None,
            matches=matches,
            error=f"rules_only: several categories matched: {', '.join(matches)}",
        )
    return KeywordResult(category=next(iter(matches)), matches=matches)
