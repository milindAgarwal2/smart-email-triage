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

Judge (v0.3, F-07, F-08, D46): with `judge_model` set, step 3 is followed by
a second opinion on classifier answers that trigger it (high-risk category,
confidence below the taxonomy threshold, or suspected injection). `agree`
keeps the answer (`decided_by = classifier+judge`). Disagree, unsure or a
judge failure sets `needs_human` with both labels as candidates and, while a
person looks, the most urgent candidate's route (shortest SLA; a tie keeps the
classifier's), so a real emergency is never delayed by the review.
Safety-rule and keyword decisions are never judged.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass

from triage.classifier import classify
from triage.judge import JudgeResult, judge
from triage.keywords import RULES_ONLY_MODEL, keyword_classify
from triage.providers import Provider
from triage.retrieval import Example, Retriever, is_novel
from triage.rules import RANK, RulesResult, apply_rules
from triage.safety import SafetyHit, check_email
from triage.sanitize import sanitize
from triage.schemas import (
    ClassifierOutput,
    DecidedBy,
    Decision,
    EmailIn,
    JudgeSummary,
    ModelsUsed,
    RetrievalSummary,
    Route,
    Sentiment,
    Urgency,
)
from triage.taxonomy import Risk, Taxonomy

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


def judge_triggers(
    out: ClassifierOutput, taxonomy: Taxonomy, retrieval: RetrievalSummary | None = None
) -> list[str]:
    """Why this classifier answer should be judged (empty: no judge). PLAN.md §4.4."""
    triggers: list[str] = []
    category = taxonomy.get(out.category)
    if category is not None and category.risk == Risk.HIGH:
        triggers.append(f"high-risk category {out.category}")
    threshold = taxonomy.thresholds.judge_below_confidence
    if out.confidence < threshold:
        triggers.append(f"confidence {out.confidence:.2f} < {threshold:.2f}")
    if out.injection_suspected:
        triggers.append("injection suspected")
    if retrieval is not None and retrieval.novel:  # F-14, D55
        if retrieval.error:
            triggers.append("retrieval failed")
        elif retrieval.best_similarity is None:
            triggers.append("novel email (no stored examples)")
        else:
            triggers.append(
                f"novel email (best similarity {retrieval.best_similarity:.2f} < "
                f"{taxonomy.thresholds.novelty_min_similarity:.2f})"
            )
    return triggers


def _retrieve(
    email: EmailIn, taxonomy: Taxonomy, retriever: Retriever
) -> tuple[list[Example], RetrievalSummary]:
    """Look up similar past emails. A failure never stops the email (hard rule #4):
    it is classified without examples and counts as novel, so the judge looks at it."""
    try:
        found = list(retriever.similar(email))
    except Exception as err:  # any store/model failure: degrade, never crash
        log.warning("retrieval failed for %s: %s", email.message_id, err)
        return [], RetrievalSummary(novel=True, error=f"retrieval failed: {err}"[:300])
    return found, RetrievalSummary(
        used=True,
        example_ids=[x.example_id for x in found],
        best_similarity=found[0].similarity if found else None,
        novel=is_novel(found, taxonomy.thresholds.novelty_min_similarity),
    )


@dataclass(frozen=True)
class _Pick:
    """What the decision uses after the judge: one candidate's label and route."""

    category: str
    subtype: str | None
    urgency: Urgency
    route: Route


def _route_with_rules(category_route: Route, rules: RulesResult) -> Route:
    route = category_route.model_copy(deep=True)
    route.sla_minutes = min(route.sla_minutes, rules.sla_minutes)
    for target in rules.notify:
        if target not in route.notify:
            route.notify.append(target)
    return route


def _most_urgent(
    out: ClassifierOutput, rules: RulesResult, verdict: JudgeResult, taxonomy: Taxonomy
) -> _Pick:
    """The candidate with the shortest SLA (a tie keeps the classifier's answer) and the
    higher urgency of the two answers, even when the category stays the same (D46)."""
    own = taxonomy.get(out.category)
    assert own is not None
    # 1. Route: the classifier's signals still apply to any candidate (extra notify, SLA cap).
    best_id, route = out.category, _route_with_rules(own.route, rules)
    for other_id in verdict.candidates[1:]:
        other = taxonomy.get(other_id)
        if other is not None and other.route.sla_minutes < route.sla_minutes:
            best_id, route = other_id, _route_with_rules(other.route, rules)

    # 2. Urgency: the highest any answer gave, so a doubted email is never downgraded.
    judge_said = verdict.output.judge_urgency if verdict.output else None
    urgency = max(
        [u for u in (rules.urgency, judge_said, verdict.blind_urgency) if u is not None],
        key=RANK.__getitem__,
    )
    if best_id == taxonomy.safety_category:
        urgency = Urgency.CRITICAL
    elif urgency == Urgency.CRITICAL:
        urgency = Urgency.HIGH  # critical is reserved for safety (D27)

    # 3. Subtype: from whichever answer named the chosen category.
    if best_id == out.category:
        subtype = out.subtype
    elif verdict.blind is not None and verdict.blind.category == best_id:
        subtype = verdict.blind.subtype
    else:
        subtype = None
    return _Pick(best_id, subtype, urgency, route)


def run_pipeline(
    email: EmailIn,
    taxonomy: Taxonomy,
    provider: Provider | None = None,
    model: str | None = None,
    *,
    few_shot: bool = False,
    judge_model: str | None = None,
    retriever: Retriever | None = None,
) -> Decision:
    """Triage one email. Never raises for a bad answer or an internal error.

    `provider=None` is rules-only mode: keywords instead of a model (F-20).
    `judge_model` turns the judge on (same provider; None = no judge).
    `retriever` adds similar past emails to the classifier prompt (v0.4); the judge
    never sees them (D56).
    """
    if email.tenant_id != taxonomy.tenant_id:
        # The caller picked the wrong taxonomy: a bug, never silently "fixed" (hard rule #5).
        raise ValueError(
            f"email tenant '{email.tenant_id}' does not match taxonomy tenant "
            f"'{taxonomy.tenant_id}'"
        )
    if provider is not None and not model:
        raise ValueError("a model id is required when a provider is given")
    if judge_model and provider is None:
        raise ValueError("the judge needs a provider; rules-only mode has no judge")
    if retriever is not None and retriever.tenant_id != taxonomy.tenant_id:
        # Another business's examples must never reach this prompt (hard rule #5).
        raise ValueError(
            f"retriever tenant '{retriever.tenant_id}' does not match taxonomy tenant "
            f"'{taxonomy.tenant_id}'"
        )

    start = time.perf_counter()
    try:
        # 1. Safety rules (code, before any LLM call).
        hits = check_email(email, taxonomy.safety_rule_sets)
        if hits:
            return _safety_decision(email, taxonomy, hits[0], start)

        retrieval = RetrievalSummary()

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

        # 2b. Classifier, with similar past emails as examples when a retriever is given.
        else:
            assert model is not None  # checked above
            examples: list[Example] = []
            if retriever is not None:
                examples, retrieval = _retrieve(email, taxonomy, retriever)
            result = classify(
                email, taxonomy, provider, model, few_shot=few_shot, examples=examples
            )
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

        # 4. Judge (only on classifier answers that trigger it).
        summary = JudgeSummary()
        verdict: JudgeResult | None = None
        judge_used: str | None = None
        triggers = judge_triggers(out, taxonomy, retrieval) if from_model and judge_model else []
        if triggers:
            assert provider is not None and judge_model is not None
            verdict = judge(email, taxonomy, out, provider, judge_model)
            judge_used = verdict.model
            cost = None if cost is None or verdict.cost_usd is None else cost + verdict.cost_usd
            o = verdict.output
            summary = JudgeSummary(
                ran=True,
                verdict=verdict.verdict,
                triggers=triggers,
                judge_category=o.judge_category if o else None,
                judge_urgency=o.judge_urgency if o else None,
                error_type=o.error_type if o else None,
                critiqued=verdict.critiqued,
                evidence_found=verdict.evidence_found,
            )
            decided_by = DecidedBy.CLASSIFIER_JUDGE

        category = taxonomy.get(out.category)
        assert category is not None  # checked by the classifier / from the taxonomy
        needs_human = verdict is not None and verdict.needs_human
        if verdict is not None and needs_human:
            pick = _most_urgent(out, rules, verdict, taxonomy)
            candidates = [*verdict.candidates]
            error = verdict.error or f"judge verdict: {verdict.verdict}"
        else:
            pick = _Pick(
                out.category, out.subtype, rules.urgency, _route_with_rules(category.route, rules)
            )
            candidates = [category.id]
            error = None
        for extra in out.secondary_categories:
            if extra not in candidates:
                candidates.append(extra)
        chosen = taxonomy.get(pick.category)
        assert chosen is not None

        return Decision(
            decision_id=_new_id(),
            tenant_id=taxonomy.tenant_id,
            message_id=email.message_id,
            taxonomy_version=taxonomy.version,
            category=chosen.id,
            label=chosen.label,
            subtype=pick.subtype,
            secondary_categories=list(out.secondary_categories),
            urgency=pick.urgency,
            # Rules-only guesses neither; None means "no model said so".
            sentiment=out.sentiment if from_model else None,
            confidence=out.confidence if from_model else None,
            needs_human=needs_human,
            candidates=candidates,
            decided_by=decided_by,
            route=pick.route,
            extracted=out.extracted,
            signals=list(out.signals),
            adjustments=list(rules.adjustments),
            # From the model, or from the sanitizer's detector (rules-only).
            injection_suspected=out.injection_suspected or clean.injection_suspected,
            error=error,
            judge=summary,
            retrieval=retrieval,
            models=ModelsUsed(classifier=used_model, judge=judge_used),
            latency_ms=_elapsed_ms(start),
            cost_usd=cost,
        )
    except Exception as err:  # never crash, never drop an email (hard rule #4)
        log.exception("pipeline error for message %s", email.message_id)
        return _fallback_decision(
            email, taxonomy, f"internal error: {type(err).__name__}: {err}", start
        )
