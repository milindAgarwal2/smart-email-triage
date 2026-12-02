# Urgency label review against `URGENCY_GUIDE` (PLAN.md Q5, D50)

Date: 2026-12-02. All 184 emails (154 eval + 30 seed) were checked against the
one shared definition in `triage/schemas.py`, applying it the same way to every
email, not only to the ones a model got "wrong". Each proposed change needed the
user's decision (`approve` / `reject`) before it was applied to
`data/hvac/emails_synthetic.jsonl`.

**Outcome (user, 2026-12-02): 13 approved and applied, 2 rejected (#11, #14 stay
`low`). The wording was refined to match (D51): information-only questions are
`low` even about the sender's own equipment, and an active water leak is `high`.**

The definition, short form:
- **normal**: the customer wants something done or answered, now or on a later
  date (visit, quote, fix, a question about their own account, plan, order,
  bill), or a complaint that needs a reply.
- **low**: nothing for us to act on: praise, vendors, job seekers, general
  questions **not about their own equipment or account**, ideas with no
  timeframe ("sometime next year").

## Proposed changes: `low` -> `normal` (15)

| # | Email | Split | Category | Why `normal` under the definition | Flag | Decision |
|---|---|---|---|---|---|---|
| 1 | hvac-h028 | eval | feedback_other/complaint | A complaint (tech 30 min late) that needs a reply | | approve |
| 2 | hvac-s005 | eval | billing/financing | Financing and rebate questions about replacing their own rooftop unit, answer wanted before a budget meeting on the 18th | **borderline**: also reads as "just gathering information" | approve |
| 3 | hvac-s012 | eval | warranty_plans/plan_renewal | Question about her own plan's coverage before paying the renewal | | approve |
| 4 | hvac-s037 | eval | maintenance/seasonal_tuneup | Wants a tune-up visit "in the next few weeks" (7 similar tune-ups are already `normal`) | | approve |
| 5 | hvac-s075 | seed | install_quote/mini_split | "Could someone come out and give us a price": a quote and a visit | | approve |
| 6 | hvac-s079 | eval | install_quote/ac | Itemized quotes for four properties, before next summer | | approve |
| 7 | hvac-s100 | eval | install_quote/heat_pump | Asks for a whole-house heat pump quote, before winter | | approve |
| 8 | hvac-s101 | seed | install_quote/ac | "Could someone come out and give us a price on a new AC?" | | approve |
| 9 | hvac-s104 | eval | warranty_plans/membership | Own membership: transfer or partial refund before a move next month | | approve |
| 10 | hvac-s108 | eval | scheduling/cancel | Cancelling a booked visit is something to do (and asks about a fee) | | approve |
| 11 | hvac-s124 | eval | feedback_other/general | Question about their own vent pipes ("keep clear", snow, bushes) | **wording**: follows "own equipment", but no visit or fix is asked for | reject (stays `low`; wording changed, D51) |
| 12 | hvac-s136 | eval | feedback_other/general | Asks us to email a copy of the tech's report from their visit | | approve |
| 13 | hvac-s143 | eval | warranty_plans/membership | Wants to add a second house to their plan | | approve |
| 14 | hvac-s149 | eval | feedback_other/general | Question about the possible asbestos tape on their own ducts, before booking | **wording**: same as #11; earlier I said this would stay `low`, which was wrong under the wording | reject (stays `low`; wording changed, D51) |
| 15 | hvac-s152 | eval | billing/invoice | Asks us to reissue and split their invoice | | approve |

## Checked, no change (169)

- **`low` kept (10)**: vendors (h017, s018, s052), job seekers (h018, s008),
  praise (s053, s130), a prospective customer asking whether we serve their
  area (s002), permit questions about work "next year" / "sometime next year"
  with nothing asked of us yet (s034, s048).
- **`normal` (112)**: every one asks for something to be done or answered about
  the sender's own equipment, account or plan, or is a complaint
  (s094, s120, s123, s145). None fits the new `low`.
- **`high` (27)**: 20 match the definition (system down in extreme weather,
  vulnerable occupants, commercial refrigeration); 7 are `high` from the
  churn_risk signal's minimum urgency (h012, h023, h024, h025, h026, s051,
  s110), which the generator's rule keeps.
- **`critical` (20)**: all are the safety category, and every safety email is
  `critical`.

## Question on the wording (not a label change)

Two active water leaks (h015, s126, emergency/water_leak) are `high`, but the
`high` clause did not mention leaks. Decision: keep both labels and add
"an active water leak" to the `high` clause (D51).

## How the approved changes were applied

`gold_urgency` changes from `low` to `normal`, and the `note` gets one added
sentence: "Urgency relabelled low -> normal under URGENCY_GUIDE (D51): <reason>."
Nothing else in the email changes. Results measured before this (D41, D42,
D48) used the old labels.
