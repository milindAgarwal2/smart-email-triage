"""Code-level safety rules (PLAN.md §4.6). Runs before any LLM call.

Hard rule #1: these rules live in code and cannot be disabled by config.
A taxonomy only chooses WHICH rule sets apply (`safety_rule_sets`).

Design:
- False negatives are unacceptable, false positives are fine. Patterns are
  deliberately broad, and there is no negation handling: "no gas smell"
  still triggers.
- Text is normalized first (Unicode, curly quotes, lower case, whitespace),
  so case, line breaks and smart quotes cannot hide a match.
- Each rule is a list of regexes; a rule fires if ANY of them matches.
  A rule can also have "combos": pairs of regexes that must BOTH appear
  within a few words of each other (used for CO symptoms + an appliance).
- The rule names (gas_smell, carbon_monoxide, ...) are the names of the
  rules in this file. The pipeline uses one as the subtype only if the
  tenant's safety category lists it.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

from triage.schemas import EmailIn

# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

# Between two key words: at least one separator, then up to 3 other words.
# "smells funny like eggs" -> smells (funny like) eggs
NEAR = r"\W+(?:\w+\W+){0,3}?"


def near(words: int) -> str:
    """Separator plus up to `words` other words in between (used by combos)."""
    return r"\W+(?:\w+\W+){0," + str(words) + "}?"


GAS = r"(?:ga[sz]{1,2}|propane)"  # gas, gass, gaz, propane
SMELL = r"(?:sme+l+\w*|odou?rs?|stench|stinks?|stinky|fumes?|whiff)"  # not "small"
BURN = r"bu(?:rn|rin|nr)\w*"  # burning, burnt, burned + typos burnig, buring
APPLIANCE = (
    r"(?:furnace|heater|heating|heat|boiler|unit|vents?|fireplace|stove|"
    r"water\W+heater|ac|a/c|hvac|thermostat)"
)
# Words that describe a burning smell without saying "burning":
# "sharp and hot, like an empty pan", "hot plastic", "charred odor".
HOT_SMELL = r"(?:hot|overheat\w*|scorch\w*|charr?(?:ed|ing)?|singe\w*|plastic|rubber)"
CO_SYMPTOM = r"(?:headaches?|dizz\w*|nause\w*|light\W?headed|vomit\w*|throwing\W+up)"
# Unsafe ways of keeping warm when the heat is out (classic CO poisoning causes).
FUEL_HEAT_SOURCE = (
    r"(?:ovens?|stoves?|burners|grills?|bbq|barbecue|charcoal|generators?|kerosene|"
    r"propane|camping\W+heaters?|camp\W+stoves?|hibachi)"
)
TO_KEEP_WARM = (
    r"(?:(?:to|for)\W+(?:heat|warm)\w*|stay\W+warm|keep\w*\W+(?:\w+\W+){0,2}?warm|"
    r"heat(?:ing)?\W+(?:the|our|my)\W+(?:house|home|place|rooms?|apartment|kitchen))"
)
INDOORS = r"(?:inside|indoors|garage|basement|bedrooms?|living\W+room|in\W+the\W+(?:house|home))"
CO_DEVICE = (
    r"(?:alarms?|detectors?|monitors?|sensors?|beep\w*|chirp\w*|poison\w*|levels?|readings?)"
)
# Combustion venting (found by the fresh batch, hvac-s168): a flue or vent pipe that
# came apart lets exhaust, and so CO, into the house. Plain room vents are not in
# this list, so "the vent cover is loose" does not fire.
VENT_PIPE = r"(?:flue\w*|exhaust\w*|chimney|b\W?vent|vent\W+(?:pipe|connector|stack|hood)s?)"
CAME_APART = (
    r"(?:separat(?:ed|ing|ion)|disconnect\w*|detach\w*|came\W+(?:loose|apart|off|out)|"
    r"fell\W+(?:off|out)|knocked\W+(?:loose|off|out)|loose|pulled\W+(?:apart|out))"
)


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(r"\b" + pattern, re.IGNORECASE)


@dataclass(frozen=True)
class Rule:
    name: str
    patterns: tuple[re.Pattern[str], ...]
    # Each combo is (a, b, words): fires if a ... b or b ... a appear with at
    # most `words` other words in between.
    combos: tuple[tuple[str, str, int], ...] = field(default_factory=tuple)

    def find(self, text: str) -> str | None:
        """Return the first matching snippet, or None."""
        for pattern in self.patterns:
            m = pattern.search(text)
            if m:
                return m.group(0)
        for a, b, words in self.combos:
            for first, second in ((a, b), (b, a)):
                m = _rx(first + near(words) + second + r"\b").search(text)
                if m:
                    return m.group(0)
        return None


# ---------------------------------------------------------------------------
# Rule sets
# ---------------------------------------------------------------------------

HVAC_GAS_CO: tuple[Rule, ...] = (
    Rule(
        name="gas_smell",
        patterns=(
            _rx(SMELL + NEAR + r"(?:of\W+)?" + GAS + r"\b"),  # smell gas, smells like gas
            _rx(GAS + r"\W+(?:\w+\W+)?" + SMELL),  # gas smell, gas-like odor
            _rx(r"gassy\b"),
            _rx(r"rott?e?n\W+eggs?\b"),  # rotten egg(s), roten eggs
            _rx(SMELL + NEAR + r"eggs?\b"),  # smells funny like eggs
            _rx(r"eggy\b"),
            _rx(r"sul(?:f|ph)ur\w*"),
            _rx(r"skunk\w*"),  # gas odorant smells like rotten eggs or skunk
            _rx(GAS + r"\W+leak\w*"),  # gas leak
            _rx(r"leak\w*\W+(?:\w+\W+){0,2}?" + GAS + r"\b"),  # leaking gas
        ),
    ),
    Rule(
        name="carbon_monoxide",
        patterns=(
            _rx(r"carbon\W*mon\w*"),  # carbon monoxide + typos
            _rx(r"mono?xide\b"),
            _rx(r"co2?" + NEAR + CO_DEVICE + r"\b"),  # CO alarm, CO levels
            _rx(CO_DEVICE + NEAR + r"co2?\b"),  # detector says CO
            # Technical reports (contractors, techs): a CO reading or exhaust coming back.
            _rx(r"(?:\d+\W*)?ppm\b"),  # "70 ppm", "70ppm CO"
            _rx(r"spillage\b"),  # exhaust spilling at a draft hood
            _rx(r"spill\w*" + NEAR + r"(?:draft|draught|hood|flue)\w*"),
            _rx(r"back\W?draft\w*"),  # backdraft, back-drafting
        ),
        combos=(
            (VENT_PIPE, CAME_APART, 6),  # "vent connector ... has separated"
            (CO_SYMPTOM, APPLIANCE, 8),  # "headaches when the furnace runs"
            (FUEL_HEAT_SOURCE, TO_KEEP_WARM, 8),  # "using the oven to heat the house"
            (FUEL_HEAT_SOURCE, INDOORS, 8),  # "generator in the garage", "grill indoors"
        ),
    ),
    Rule(
        name="burning_smell",
        patterns=(
            _rx(BURN + r"\W+(?:\w+\W+){0,2}?" + SMELL),  # burning (plastic) smell
            _rx(SMELL + NEAR + r"(?:" + BURN + r"|scorch\w*|melt\w*|smoke\w*)"),
            _rx(r"smok(?:e|es|ed|ing|ey|y)\b"),
            _rx(r"(?:flames?|on\W+fire|caught\W+fire|fire\W+hazard)\b"),
            _rx(r"scorch\w*"),
            _rx(r"melt(?:ed|ing|s)?\b(?!\W+down)"),  # not "kids are melting down"
        ),
        combos=((SMELL, HOT_SMELL, 12),),  # "odor ... sharp and hot, like an empty pan"
    ),
    Rule(
        name="electrical_sparks",
        patterns=(
            _rx(r"spark(?!l)\w*"),  # spark, sparks, sparking; not "sparkling"
            _rx(r"arc(?:ing|ed|s)\b"),
            _rx(r"electric\w*" + NEAR + SMELL),  # electrical smell
            _rx(SMELL + NEAR + r"electric\w*"),  # smells electrical
            _rx(r"electric\w*\W+shock\w*"),
            _rx(r"shock(?:ed|s)?\W+me\b"),
        ),
    ),
)

# Every rule set a taxonomy may enable. The name is what goes in the YAML.
RULE_SETS: dict[str, tuple[Rule, ...]] = {
    "hvac_gas_co": HVAC_GAS_CO,
}

# Names a taxonomy may list under `safety_rule_sets` (checked by taxonomy.py).
KNOWN_RULE_SETS: frozenset[str] = frozenset(RULE_SETS)


# ---------------------------------------------------------------------------
# Checking text
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SafetyHit:
    rule_set: str
    rule: str
    matched_text: str

    @property
    def hit_id(self) -> str:
        """Stored in Decision.safety_rule_hit, e.g. 'hvac_gas_co:gas_smell'."""
        return f"{self.rule_set}:{self.rule}"


_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def normalize(text: str) -> str:
    """Unicode-normalize, straighten quotes, lower-case, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).lower()
    return " ".join(text.split())


def check_safety(text: str, rule_sets: Iterable[str]) -> list[SafetyHit]:
    """Return one hit per rule that fires, in rule order. Empty list = no hazard found."""
    clean = normalize(text)
    hits: list[SafetyHit] = []
    for set_name in rule_sets:
        rules = RULE_SETS.get(set_name)
        if rules is None:
            # Unreachable for a taxonomy that passed validation; fail loudly if it happens.
            raise ValueError(f"unknown safety rule set '{set_name}'")
        for rule in rules:
            snippet = rule.find(clean)
            if snippet is not None:
                hits.append(SafetyHit(set_name, rule.name, snippet))
    return hits


def check_email(email: EmailIn, rule_sets: Iterable[str]) -> list[SafetyHit]:
    """Check subject + raw body.

    Uses the RAW body on purpose: a hazard mentioned in quoted reply history
    must still trigger, even though the sanitizer later strips that history.
    """
    return check_safety(f"{email.subject}\n{email.body}", rule_sets)
