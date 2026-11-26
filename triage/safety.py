"""Code-level safety rules (PLAN.md §4.6). Runs before any LLM call.

The actual patterns are added in the next v0.1 step. For now this module only
declares which rule-set names exist, so taxonomy files can be validated
against them.
"""

# Names a taxonomy may list under `safety_rule_sets`. Every name here must
# have a real rule set implemented in this module.
KNOWN_RULE_SETS: frozenset[str] = frozenset({"hvac_gas_co"})
