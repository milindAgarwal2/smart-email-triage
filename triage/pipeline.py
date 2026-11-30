"""The triage pipeline: safety rules -> classifier -> rules -> decision
(PLAN.md §3, §4.5; F-09, F-10, F-21).

    decision = run_pipeline(email, taxonomy, provider, model)

Always returns a Decision (hard rule #4): a safety hit, a classified email,
or the taxonomy's fallback (`needs_human`) with the reason in `error`.

1. Safety rules run first, in code, on the raw subject + body (hard rule #1).
   A hit decides immediately: safety category, `critical`, no model call.
2. Otherwise the classifier runs. If it gives up (bad answers, provider
   error), the email goes to the fallback route.
3. Otherwise the post-classifier rules set the final urgency, add the
   signals' notify targets and may shorten the SLA (D36). The route's team
   comes only from the category (free text never drives routing, hard rule #3).

Rules-only mode (`provider=None`, no API key; F-20, D37): step 2 uses the
taxonomy's keywords instead of a model. Exactly one category matching decides
(urgency starts at `normal`, then step 3 runs as usual); otherwise fallback.

The judge is not run yet (v0.3); `judge.ran` is always False here.
"""

from __future__ import annotations

import logging
import time
import uuid

from triage.classifier import classify
from triage.keywords import RULES_ONLY_MODEL, keyword_classify
from triage.providers import Provider
from triage.rules import apply_rules
from triage.safety import SafetyHit, check_email
from triage.sanitize import sanitize
from triage.schemas import (
    ClassifierOutput,
    DecidedBy,
    Decision,
    EmailIn,
    ModelsUsed,
    Route,
    Sentiment,
    Urgency,
)
from triage.taxonomy import Taxonomy

log = logging.getLogger(__name__)

FALLBACK_URGENCY = Urgency.NORMAL  # a human reviewer sets the real one
KEYWORD_URGENCY = Urgency.NORMAL  # rules-only: no model to judge it; the rules may raise it


def _new_id() -> str:
    return f"dec_{uuid.uuid4().hex}"


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _safety_decision(email: EmailIn, taxonomy: Taxonomy, hit: SafetyHit, start: float) -> Decision:
    # A taxonomy with safety rule sets always has a valid safety_category (checked at load).
    category = taxonomy.get(taxonomy.safety_category or "")
    assert category is not None
    return Decision(
        decision_id=_new_id(),
        tenant_id=taxonomy.tenant_id,
        message_id=email.message_id,
        taxonomy_version=taxonomy.version,
        category=category.id,
        label=category.label,
        # Rule names match the HVAC safety subtypes (gas_smell, ...); otherwise None.
        subtype=hit.rule if hit.rule in category.subtypes else None,
        urgency=Urgency.CRITICAL,
        candidates=[category.id],
        decided_by=DecidedBy.SAFETY_RULE,
        safety_rule_hit=hit.hit_id,
        route=category.route.model_copy(deep=True),
        latency_ms=_elapsed_ms(start),
        cost_usd=0.0,
    )


def _fallback_decision(
    email: EmailIn,
    taxonomy: Taxonomy,
    error: str,
    start: float,
    *,
    model: str | None = None,
    cost: float | None = 0.0,
    injection_suspected: bool = False,
    candidates: list[str] | None = None,
) -> Decision:
    fallback = taxonomy.fallback
    return Decision(
        decision_id=_new_id(),
        tenant_id=taxonomy.tenant_id,
        message_id=email.message_id,
        taxonomy_version=taxonomy.version,
        category=fallback.id,
        label=fallback.label,
        urgency=FALLBACK_URGENCY,
        needs_human=True,
        candidates=list(candidates or []),
        decided_by=DecidedBy.FALLBACK,
        route=fallback.route.model_copy(deep=True),
        injection_suspected=injection_suspected,
        error=error,
        models=ModelsUsed(classifier=model),
        latency_ms=_elapsed_ms(start),
        cost_usd=cost,
    )


def _keyword_output(category: str) -> ClassifierOutput:
    """A stand-in classifier answer so the rules (step 3) run unchanged.

    Only `category`, `urgency` and `signals` are read by the rules; the
    placeholder sentiment and confidence are never copied into the Decision.
    """
    return ClassifierOutput(
        category=category,
        urgency=KEYWORD_URGENCY,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.0,
    )


def run_pipeline(
    email: EmailIn,
    taxonomy: Taxonomy,
    provider: Provider | None = None,
    model: str | None = None,
    *,
    few_shot: bool = False,
) -> Decision:
    """Triage one email. Never raises for a bad answer or an internal error.

    `provider=None` is rules-only mode: keywords instead of a model (F-20).
    """
    if email.tenant_id != taxonomy.tenant_id:
        # The caller picked the wrong taxonomy: a bug, never silently "fixed" (hard rule #5).
        raise ValueError(
            f"email tenant '{email.tenant_id}' does not match taxonomy tenant "
            f"'{taxonomy.tenant_id}'"
        )
    if provider is not None and not model:
        raise ValueError("a model id is required when a provider is given")

    start = time.perf_counter()
    try:
        # 1. Safety rules (code, before any LLM call).
        hits = check_email(email, taxonomy.safety_rule_sets)
        if hits:
            return _safety_decision(email, taxonomy, hits[0], start)

        # 2a. Rules-only: keywords pick the category, or a human does.
        if provider is None:
            kw = keyword_classify(email, taxonomy)
            if kw.category is None:
                return _fallback_decision(
                    email,
                    taxonomy,
                    kw.error or "rules_only: no decision",
                    start,
                    model=RULES_ONLY_MODEL,
                    candidates=kw.candidates,
                )
            out = _keyword_output(kw.category)
            decided_by = DecidedBy.KEYWORDS
            used_model = RULES_ONLY_MODEL
            cost: float | None = 0.0
            from_model = False

        # 2b. Classifier.
        else:
            assert model is not None  # checked above
            result = classify(email, taxonomy, provider, model, few_shot=few_shot)
            if result.output is None:
                return _fallback_decision(
                    email,
                    taxonomy,
                    result.error or "classifier gave no answer",
                    start,
                    model=result.model,
                    cost=result.cost_usd,
                    injection_suspected=bool(result.injection_signals),
                )
            out = result.output
            decided_by = DecidedBy.CLASSIFIER
            used_model = result.model
            cost = result.cost_usd
            from_model = True

        # 3. Post-classifier rules, on the same cleaned text the model saw.
        clean = sanitize(email)
        rules = apply_rules(out, taxonomy, f"{clean.subject}\n{clean.body}")

        category = taxonomy.get(out.category)
        assert category is not None  # checked by the classifier / from the taxonomy
        route: Route = category.route.model_copy(deep=True)
        route.sla_minutes = rules.sla_minutes
        for target in rules.notify:
            if target not in route.notify:
                route.notify.append(target)

        return Decision(
            decision_id=_new_id(),
            tenant_id=taxonomy.tenant_id,
            message_id=email.message_id,
            taxonomy_version=taxonomy.version,
            category=category.id,
            label=category.label,
            subtype=out.subtype,
            secondary_categories=list(out.secondary_categories),
            urgency=rules.urgency,
            # Rules-only guesses neither; None means "no model said so".
            sentiment=out.sentiment if from_model else None,
            confidence=out.confidence if from_model else None,
            candidates=[category.id, *out.secondary_categories],
            decided_by=decided_by,
            route=route,
            extracted=out.extracted,
            signals=list(out.signals),
            adjustments=list(rules.adjustments),
            # From the model, or from the sanitizer's detector (rules-only).
            injection_suspected=out.injection_suspected or clean.injection_suspected,
            models=ModelsUsed(classifier=used_model),
            latency_ms=_elapsed_ms(start),
            cost_usd=cost,
        )
    except Exception as err:  # never crash, never drop an email (hard rule #4)
        log.exception("pipeline error for message %s", email.message_id)
        return _fallback_decision(
            email, taxonomy, f"internal error: {type(err).__name__}: {err}", start
        )
