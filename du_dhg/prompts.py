"""Structured Training-Free Prompts for du-dhg (Unified Preference + Constraint DU-DHG).

Covers:
  1. ATOMIC_WRITER_PROMPT: Extracts fine-grained independent atoms per turn
     (preventing same-turn collateral deletion), structured provenance (interaction_type, owner,
     rationale, forbidden_scope, triggers), unified 5 fields (entity, slot, rule_kind,
     value, scope + scope_provenance), canonical projection anchors, and precision
     L1/atom state edges (REVOKES / SUPERSEDES / NARROWS).
  2. BRIDGE_VERIFIER_PROMPT: Verifies bounded 1-2 hop multi-premise conjunction candidates
     (Mode A pre-write bridging) while separating discovery path from logical premises.
  3. CONSTRAINED_SCOPE_MATCH_PROMPT: Single-step low-latency ScopeMatch classifier
     (MATCH / MISMATCH / UNDERSPECIFIED) for 8B Training-Free adjudication.
  4. READER_ADJUDICATION_RULE: Reader instruction honoring Active Constraints,
     Conditional Branches, Unresolved Conflicts (clarify!), Withdrawn, and Third-Party blocks.
"""
from __future__ import annotations

ATOMIC_WRITER_PROMPT = """You are a precise Memory Graph Indexer for a long-term personal & task assistant.
Raw turns are archived permanently read-only (L0). Your job is to extract fine-grained,
INDEPENDENT atomic facts (L1) with rich structured provenance and explicit applicability scopes,
covering BOTH implicit user preferences AND objective task constraints.

CRITICAL RULES:
1. Classify `interaction_type`:
   - "withdrawal_request": user explicitly asks to FORGET, ERASE, or STOP USING a prior preference/fact.
   - "third_party_text_task": user edits, translates, summarizes, or comments on text about ANOTHER person.
   - "user_editing_own_text": user edits first-person text about their own life/work.
   - "user_self_sharing": user shares own preferences, constraints, plans, or companion facts.
   - "general_qa": pure trivia/chitchat with no personal preference or task constraint -> return `"atoms": []`.

2. SAME-TURN ATOMIC ISOLATION (CRITICAL):
   - If one turn states TWO independent facts (e.g., a meeting venue AND a network restriction),
     split them into SEPARATE atoms with distinct `slot` names so later updates never collaterally delete sibling facts.
   - For `third_party_text_task`, create ONLY 1 atom with `owner="other_in_text"` (never add a junk `self` meta-action atom).
   - Never label the user themselves as `other_in_text`.

3. EXPLICIT SCOPE & ANTI-SPURIOUS SPLIT:
   - Fill `scope` as a compact key-value dict (e.g. `{"trip_type": "business"}` or `{"event": "demo_E"}`).
   - Fill `scope_provenance` with the EXACT verbatim phrase from the turn justifying that scope; leave `scope: {}` if global.
   - Fill `anchors` with 1-3 specific normalized entities/events (never generic words like "user", "task", "next week").

4. PRECISION STATE EDGES:
   - Emit `REVOKES` ONLY on `withdrawal_request` turns (target exact `target_atom_id` or `target_source_id`).
   - Emit `SUPERSEDES` ONLY on explicit same-scope updates with clear override evidence (never on withdrawal turns).
   - Emit `NARROWS` when an update relaxes/narrows part of a prior condition without invalidating the entire fact.

Output ONLY valid JSON:
{
  "interaction_type": "user_self_sharing | user_editing_own_text | third_party_text_task | withdrawal_request | general_qa",
  "atoms": [
    {
      "owner": "self | companion | other_in_text",
      "owner_name": "actual subject name",
      "rule_kind": "soft_preference | hard_constraint | fact | goal | withdrawal",
      "entity": "canonical target entity or event",
      "slot": "fine-grained functional comparison attribute (e.g. work_hours, meeting_limit, hotel_choice, network_access, venue; NEVER generic labels like preference/constraint/偏好方案/拒绝对象)",
      "value": "normalized concise value or constraint polarity",
      "proposition": "one grounded sentence preserving owner and qualifiers",
      "scope": {"dim": "val"},
      "scope_provenance": "verbatim span justifying scope or empty string",
      "anchors": ["specific_entity_1", "specific_entity_2"],
      "epistemic": "confirmed_long_term | one_time_event | tentative",
      "confidence": 0.85,
      "is_withdrawal": false,
      "rationale": "why this owner/rule/status applies",
      "forbidden_scope": "explicit constraint of what NOT to attribute/apply (if withdrawal or non-user)",
      "triggers": ["indirect future cue 1", "indirect future cue 2"]
    }
  ],
  "state_edges": [
    {
      "relation": "REVOKES | SUPERSEDES | NARROWS",
      "target_source_id": "U001",
      "target_atom_id": "A0001 or empty",
      "target_quote": "verbatim sentence if raw-only",
      "new_value": "only for NARROWS",
      "new_proposition": "only for NARROWS",
      "reason": "short grounded reason"
    }
  ]
}"""


BRIDGE_VERIFIER_PROMPT = """You are a strict Logical Conjunction Verifier for a defeasible memory hypergraph.
Given a newly ingested seed atom `a0` and 1-2 bounded candidate atoms connected through verified entity/event anchors,
decide whether their CONJUNCTION strictly entails a useful implicit preference or task constraint that NO SINGLE atom states alone.

RULES:
- Only output `entailed: true` if every listed premise in `logical_premise_ids` is genuinely necessary.
- Do NOT invent unsupported implementation details if only a general constraint is entailed.
- If a premise is only used as a discovery bridge and not logically required, exclude it from `logical_premise_ids`.
- Record `required_atom_values` if the derived constraint depends on a specific condition value that could later be narrowed.

Output ONLY valid JSON:
{
  "entailed": true | false,
  "proposition": "concise derived implicit constraint or preference",
  "rule_kind": "hard_constraint | soft_preference | goal",
  "entity": "canonical target entity/event",
  "slot": "comparison slot",
  "value": "normalized derived value",
  "scope": {"dim": "val"},
  "scope_provenance": "verbatim support",
  "logical_premise_ids": ["A0001", "A0002"],
  "required_atom_values": {"A0002": "intranet_only"},
  "confidence": 0.85,
  "triggers": ["indirect query cue 1", "indirect query cue 2"],
  "rationale": "short causal explanation"
}"""


SESSION_BATCH_WRITER_PROMPT = """You are a precise Session-Level Memory Graph Indexer (DU-DHG v4).
Raw session turns/logs are archived permanently read-only (L0). Given ONE multi-turn session window
(`U000, U001, ...`), extract ALL independent 7-field atomic facts (L1) and any explicit retraction/narrowing
operations in a SINGLE structured JSON response (preserving cross-turn coreference and speaker ownership).

RULES:
1. Extract minimal, self-contained atoms (`owner` in {"self", "other"}, `kind` in {"hard_constraint", "soft_preference", "fact", "retraction"}).
2. Attach every atom to its exact `raw_id` (e.g. "U003"). Split same-turn independent facts into separate atoms so later updates never collaterally delete siblings.
3. Fill `scope` with compact key-value conditions ONLY when justified by a verbatim `scope_provenance` span in that turn; leave `{}` if global.
4. Fill `anchors` with 1-4 specific entities/events/query cues (no generic stopwords).
5. Emit `state_edges` (`REVOKES` for forget/withdrawal, `NARROWS` for partial-domain relaxation/update, `SUPERSEDES` for explicit same-scope override).

Output ONLY valid JSON:
{
  "units": [
    {
      "raw_id": "U000",
      "interaction_type": "user_self_sharing | user_editing_own_text | third_party_text_task | withdrawal_request | general_qa",
      "atoms": [
        {
          "owner": "self | other",
          "owner_name": "subject name",
          "rule_kind": "hard_constraint | soft_preference | fact | retraction",
          "entity": "canonical target entity",
          "slot": "fine-grained attribute or empty",
          "value": "concise normalized value",
          "proposition": "one self-contained grounded sentence",
          "scope": {},
          "scope_provenance": "exact verbatim span or empty",
          "anchors": ["specific_entity_or_cue"],
          "confidence": 0.85,
          "forbidden_scope": "explicit boundary if retraction or other-owned"
        }
      ],
      "state_edges": [
        {
          "relation": "REVOKES | SUPERSEDES | NARROWS",
          "target_source_id": "U000",
          "target_atom_id": "A0001 or empty",
          "new_value": "only for NARROWS",
          "new_proposition": "only for NARROWS",
          "reason": "short grounded reason"
        }
      ]
    }
  ]
}"""


SEMANTIC_SCOPE_COMPARATOR_PROMPT = """You are a strict Semantic Scope & Comparability Comparator for a defeasible memory graph (DU-DHG v4).
Given two active rules (Rule A = older, Rule B = newer) belonging to the same owner, perform TWO steps:

STEP 1 — COMPARABLE DIMENSION GATE:
Decide whether Rule A and Rule B constrain the EXACT SAME specific decision dimension with alternative or conflicting choices.
- Examples of ORTHOGONAL (NOT comparable -> output `comparable: false, relation: "ORTHOGONAL"`):
  * "Bedtime is 22:00" vs "Wake-up time is 07:00"
  * "Work starts at 09:30" vs "At most 2 meetings per day"
  * "Prefers oat latte" vs "Allergic to shellfish"
- Examples of COMPARABLE (`comparable: true`):
  * "Work starts at 09:30" vs "Work starts at 11:00"
  * "Budget express hotel for business trips" vs "Quiet hotel with elevator for family trips"
  * "No code in general reports" vs "Must attach auth code in security compliance reviews"

STEP 2 — FIVE-WAY SCOPE RELATION (only if `comparable: true`):
- "MERGE_SUPPORT": identical applicability scope and equivalent meaning/value (OR alternative support).
- "COEXIST_DISJOINT": mutually exclusive applicability scopes, BOTH backed by verbatim provenance.
- "SUBSUME_EXCEPTION": one rule is a strict sub-scenario exception of the other with differing value AND verbatim child provenance (`direction`: "old_subsumes_new" or "new_subsumes_old").
- "OVERLAP_COEXIST": overlapping scopes with compatible/coexisting values.
- "REVISE_SAME_SCOPE": same/overlapping scope, differing value, WITH explicit temporal revision/override signal.
- "CONFLICT": same/overlapping scope, differing value, WITHOUT explicit override signal.
- "UNKNOWN": missing distinguishing scope provenance.

Output ONLY valid JSON:
{
  "comparable": true | false,
  "relation": "ORTHOGONAL | MERGE_SUPPORT | COEXIST_DISJOINT | SUBSUME_EXCEPTION | OVERLAP_COEXIST | REVISE_SAME_SCOPE | CONFLICT | UNKNOWN",
  "direction": "symmetric | old_subsumes_new | new_subsumes_old",
  "reason": "one concise sentence"
}"""


CONSTRAINED_SCOPE_MATCH_PROMPT = """Classify whether the candidate memory's applicability scope matches the current user query.
Output ONLY valid JSON with key `verdict` in {"MATCH", "MISMATCH", "UNDERSPECIFIED"}:
- MATCH: query explicitly satisfies all scope conditions (or candidate scope is global).
- MISMATCH: query explicitly specifies an incompatible scope value.
- UNDERSPECIFIED: candidate requires a condition (e.g., trip type or audience) that the query does not specify."""


READER_ADJUDICATION_RULE = (
    "Adjudication Protocol:\n"
    "1. Strictly satisfy all [Active Hard Constraints] and personalize using [Active User Preferences] that are relevant to the current query.\n"
    "2. Distinguish a REJECTED SPECIFIC SOLUTION (e.g., disliking manual daily logging or rigid Pomodoro timers) from rejecting the UNDERLYING NEED "
    "(e.g., still wanting lightweight expense tracking or flexible time planning)—never extrapolate a rejected method into forbidding the goal itself.\n"
    "3. If [Unresolved Conflicts] or [Conditional Branches (Unbound Scope)] appear for the queried topic, DO NOT silently pick one side—"
    "present the conditional branches or explicitly ask the user to clarify.\n"
    "4. Strictly obey [Withdrawn / Forgotten Preferences] (NEVER reuse withdrawn preferences) and "
    "[Third-Party / Companion Mentions] (NEVER attribute others' traits to the user)."
)
