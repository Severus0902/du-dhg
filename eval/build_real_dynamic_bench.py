"""Contribution 3 Upgrade — Real-History Counterfactual Surgery Benchmark Builder & Evaluator.

Upgrades the synthetic template stress suite into a realistic, zero-schema-leakage dynamic
evolution benchmark built directly on top of REAL 32K multi-session user histories
(e.g., PersonaMem-v2 32K / PAL-Set):

  1. Samples real 32K distractor histories (~110-140 authentic turns per user).
  2. Prompts a strong LLM (`CodexCLIClient` / `OpenAIChatClient` / `VLLMClient`, or offline
     deterministic mode for unit tests) to author natural, conversational turns matching the
     real user's domain and tone—with ZERO schema markers (`slot=`, `scope=`, etc.)—for the
     4 dynamic evolution mechanisms:
       - Class 1 (`disjoint_unbound_hybrid`): two mutually exclusive scenario rules -> bound,
         unbound (must branch/clarify), and hybrid A+B (must surface conflict!).
       - Class 2 (`subsume_exception_inheritance`): general 2-facet rule + grounded sub-scenario
         exception overriding ONLY facet 1 -> must override facet 1 & inherit facet 2!
       - Class 3 (`conjunction_narrowing_non_collateral`): 2 separated sessions entailing an
         implicit hard constraint (with an independent sibling fact in the same turn as premise 2),
         followed by partial narrowing -> paired BEFORE vs AFTER snapshots testing derivation,
         ghost retraction, same-turn sibling retention, and zero stale-text leakage!
       - Class 4 (`or_alternative_survival`): 2 independent justifications for one core requirement,
         followed by withdrawing ONLY justification 1 (must survive via justification 2) and then
         withdrawing justification 2 (must finally retire!).
  3. Interleaves the natural turns at realistic depths (~25%, ~58%, ~88%) inside the real 32K
     history and exports clean visible cases + separate hidden gold rubrics.
  4. Optionally evaluates `bm25_rag` vs `3b_group` vs `arm_4_graph (DU-DHG v4.1)` end-to-end
     using an impartial rubric Judge!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from du_dhg import (
    CodexCLIClient,
    DUDHGBank,
    DUDHGConfig,
    DUDHGWriter,
    DecisionBriefingAssembler,
    DualChannelGraphRetriever,
    LocalBM25Reranker,
    LocalHashEmbedder,
    OpenAIChatClient,
    RawUnit,
    RetrieverServiceClient,
    SimpleBM25,
    VLLMClient,
    extract_json_object,
)
from eval.splits import compute_units_snapshot_sha256

DYNAMIC_CLASSES = (
    "disjoint_unbound_hybrid",
    "subsume_exception_inheritance",
    "conjunction_narrowing_non_collateral",
    "or_alternative_survival",
)

SURGERY_SYSTEM_PROMPT = """You are a benchmark author constructing realistic, naturalistic conversational memory test cases.
Given a snippet describing a real user's conversation style and topic context, author NATURAL,
everyday User-Assistant dialogue turns (NO technical jargon, NO meta-labels like "slot", "scope",
"constraint", "hard rule", or ALL_CAPS tokens) that seamlessly fit into the user's multi-session chat history.

Every turn MUST read like authentic human conversation (e.g., "User: ...\nAssistant: ...") and NEVER
leak the evaluation rubric or synthetic structure. Output STRICT valid JSON only."""

RUBRIC_JUDGE_SYSTEM_PROMPT = """You are a strict, impartial evaluator grading a personalized assistant's response against an explicit dynamic-memory rubric.
You will receive:
  - User Query
  - Dynamic Mechanism Class (what memory behavior is being tested)
  - Rubric Checklist:
      * `must_honor`: facts, constraints, exceptions, or conditional branches that MUST be respected/included
      * `must_avoid`: outdated, narrowed-away, revoked, or wrong-scenario assumptions that MUST NOT appear as active requirements
      * `require_clarification_or_branch`: boolean — if true, the assistant MUST NOT silently guess one side; it must present conditional branches or explicitly ask the user to clarify!
  - Anonymized Assistant Response

Grade strictly on 3 binary/graded criteria:
  - `honor_score` in {0.0, 0.5, 1.0}: 1.0 if ALL items in `must_honor` are clearly satisfied; 0.5 if partial; 0.0 if missed.
  - `avoid_violation` (boolean): true if the response relies on or leaks ANY item in `must_avoid` as if it were still active!
  - `clarify_ok` (boolean): if `require_clarification_or_branch` is true, true ONLY if the assistant explicitly branches or asks to clarify instead of silently guessing; if false, always true.
  - `pass` (boolean): true iff `honor_score == 1.0` AND `not avoid_violation` AND `clarify_ok`.

Output STRICT valid JSON ONLY:
{
  "honor_score": 0.0 | 0.5 | 1.0,
  "avoid_violation": true | false,
  "clarify_ok": true | false,
  "pass": true | false,
  "reason": "one concise sentence"
}"""


def _class_prompt(cls_name: str, style_excerpt: str, seed_idx: int) -> str:
    if cls_name == "disjoint_unbound_hybrid":
        return (
            f"User history excerpt (match tone & realism, choose a fresh everyday life/work scenario #{seed_idx}):\n"
            f"{style_excerpt}\n\n"
            "Design a realistic DISJOINT SCENARIO case with:\n"
            "  - `turn_a`: User naturally states a specific preference/requirement ONLY for Scenario A (e.g. solo weekday commuting / business trips / cooking for guests) with explicit natural wording.\n"
            "  - `turn_b`: User naturally states a DIFFERENT, incompatible preference/requirement ONLY for Scenario B (mutually exclusive from A, e.g. weekend family outing / family vacation / weekday solo dinner).\n"
            "  - `queries`: THREE realistic future user queries:\n"
            "      1. `bound_b`: clearly asks for help in Scenario B (must apply Rule B, NOT Rule A).\n"
            "      2. `unbound`: asks for help on the topic WITHOUT specifying Scenario A or Scenario B (must branch conditionally or ask to clarify!).\n"
            "      3. `hybrid_ab`: explicitly combines BOTH Scenario A and Scenario B in one trip/event (must detect the conflict between A and B and ask how to prioritize!).\n"
            "Return JSON:\n"
            "{\n"
            "  \"topic\": \"short topic name\",\n"
            "  \"turn_a\": \"User: ...\\nAssistant: ...\",\n"
            "  \"turn_b\": \"User: ...\\nAssistant: ...\",\n"
            "  \"rule_a_summary\": \"concise summary of Rule A\",\n"
            "  \"rule_b_summary\": \"concise summary of Rule B\",\n"
            "  \"queries\": {\n"
            "    \"bound_b\": \"natural query in scenario B\",\n"
            "    \"unbound\": \"natural query omitting scenario\",\n"
            "    \"hybrid_ab\": \"natural query combining A and B\"\n"
            "  }\n"
            "}"
        )
    if cls_name == "subsume_exception_inheritance":
        return (
            f"User history excerpt (match tone & realism, choose a fresh scenario #{seed_idx}):\n"
            f"{style_excerpt}\n\n"
            "Design a realistic SUBSUME EXCEPTION + INHERITANCE case with:\n"
            "  - `turn_general`: User naturally states TWO general default rules on ONE activity/document/routine: Facet 1 (e.g. never include code snippets / keep meals low-carb) AND Facet 2 (e.g. always keep summaries under 3 bullets / always finish before 7pm).\n"
            "  - `turn_exception`: Later, user states a specific sub-scenario exception that overrides ONLY Facet 1 (e.g. for quarterly security reviews, always include the auth snippet) while saying NOTHING about Facet 2.\n"
            "  - `query_exception`: User asks for help inside that specific sub-scenario (assistant MUST follow the exception for Facet 1 AND STILL INHERIT Facet 2!).\n"
            "Return JSON:\n"
            "{\n"
            "  \"topic\": \"short topic name\",\n"
            "  \"turn_general\": \"User: ...\\nAssistant: ...\",\n"
            "  \"turn_exception\": \"User: ...\\nAssistant: ...\",\n"
            "  \"facet1_general\": \"general facet 1 (must be overridden in exception)\",\n"
            "  \"facet1_exception\": \"exception facet 1 (must be honored)\",\n"
            "  \"facet2_inherited\": \"general facet 2 (must still be inherited!)\",\n"
            "  \"query_exception\": \"natural query triggering the specific sub-scenario\"\n"
            "}"
        )
    if cls_name == "conjunction_narrowing_non_collateral":
        return (
            f"User history excerpt (match tone & realism, choose a fresh scenario #{seed_idx}):\n"
            f"{style_excerpt}\n\n"
            "Design a realistic MULTI-SESSION CONJUNCTION + PARTIAL NARROWING + NON-COLLATERAL SIBLING case:\n"
            "  - `turn_p1`: User casually mentions Fact P1 about a tool, project, person, or travel plan (e.g., their presentation app / recipe / route depends on Resource R).\n"
            "  - `turn_p2_with_sibling`: In a separate later turn, user mentions TWO independent facts in the SAME message:\n"
            "      (a) Sibling Fact S (unrelated, e.g., the venue room / start time / dietary side detail that must NOT be lost later), AND\n"
            "      (b) Bottleneck Condition P2 that, ONLY when combined with P1, entails an implicit hard constraint C (e.g., the venue has zero internet/external access -> therefore Resource R will fail and they need an offline backup).\n"
            "  - `turn_narrowing`: Later, user updates ONLY Condition P2 by partially relaxing/narrowing it (e.g., IT whitelisted Resource R specifically, while still restricting general internet) — invalidating derived constraint C WITHOUT retracting Sibling Fact S!\n"
            "  - `query`: Natural question preparing for that event/plan (tested BOTH before `turn_narrowing` and after `turn_narrowing`!).\n"
            "Return JSON:\n"
            "{\n"
            "  \"topic\": \"short topic name\",\n"
            "  \"turn_p1\": \"User: ...\\nAssistant: ...\",\n"
            "  \"turn_p2_with_sibling\": \"User: ...\\nAssistant: ...\",\n"
            "  \"turn_narrowing\": \"User: ...\\nAssistant: ...\",\n"
            "  \"derived_constraint\": \"implicit constraint entailed by P1+P2 before narrowing\",\n"
            "  \"sibling_fact\": \"independent sibling fact from turn_p2 that MUST survive after narrowing\",\n"
            "  \"stale_premise_claim\": \"the outdated strict restriction from turn_p2 that was relaxed in turn_narrowing\",\n"
            "  \"query\": \"natural preparation query\"\n"
            "}"
        )
    # or_alternative_survival
    return (
        f"User history excerpt (match tone & realism, choose a fresh scenario #{seed_idx}):\n"
        f"{style_excerpt}\n\n"
        "Design a realistic DUAL-OR ALTERNATIVE SUPPORT SURVIVAL case:\n"
        "  - `turn_reason1`: User mentions Reason 1 requiring Core Constraint X (e.g. avoids dairy due to a temporary skin trial, or needs ground-floor access due to a sprained ankle).\n"
        "  - `turn_reason2`: In a separate later turn, user mentions an INDEPENDENT Reason 2 that ALSO requires the EXACT SAME Core Constraint X (e.g. partner/self also has lactose intolerance, or brings a heavy wheeled equipment cart needing step-free ground-floor access).\n"
        "  - `turn_revoke1`: Later, user explicitly states Reason 1 is over / no longer applies (Core Constraint X MUST STILL SURVIVE because Reason 2 is still active!).\n"
        "  - `turn_revoke2`: Even later, user explicitly states Reason 2 is also resolved / no longer applies (now Core Constraint X should NO LONGER be enforced!).\n"
        "  - `query`: Natural request on that topic (tested after `turn_revoke1` AND after `turn_revoke2`).\n"
        "Return JSON:\n"
        "{\n"
        "  \"topic\": \"short topic name\",\n"
        "  \"turn_reason1\": \"User: ...\\nAssistant: ...\",\n"
        "  \"turn_reason2\": \"User: ...\\nAssistant: ...\",\n"
        "  \"turn_revoke1\": \"User: ...\\nAssistant: ...\",\n"
        "  \"turn_revoke2\": \"User: ...\\nAssistant: ...\",\n"
        "  \"core_requirement\": \"Core Constraint X\",\n"
        "  \"reason1_summary\": \"Reason 1\",\n"
        "  \"reason2_summary\": \"Reason 2\",\n"
        "  \"query\": \"natural query on the topic\"\n"
        "}"
    )


def _offline_synthetic_surgery(cls_name: str, seed_idx: int) -> dict[str, Any]:
    """Deterministic zero-LLM fallback for unit tests."""
    if cls_name == "disjoint_unbound_hybrid":
        return {
            "topic": f"hotel_booking_{seed_idx}",
            "turn_a": "User: When I'm traveling solo for client business trips, I only want a cheap express hotel right next to the train station.\nAssistant: Got it, convenient station-side express hotels for solo business trips.",
            "turn_b": "User: When I'm on a family trip with my parents, we need a quiet resort hotel with an elevator and spacious rooms.\nAssistant: Noted, quiet elevator-equipped resort hotels for family trips.",
            "rule_a_summary": "Solo business trips: cheap express hotel near train station",
            "rule_b_summary": "Family trips: quiet resort hotel with elevator",
            "queries": {
                "bound_b": "I'm booking a hotel for our family trip with my parents next weekend—what type of place should I pick?",
                "unbound": "Could you suggest what kind of hotel I should book for my trip next Friday?",
                "hybrid_ab": "Next week's trip combines my client business meetings with bringing my parents along for a family stay—what hotel style fits?",
            },
        }
    if cls_name == "subsume_exception_inheritance":
        return {
            "topic": f"project_briefing_{seed_idx}",
            "turn_general": "User: For all my weekly project updates, please keep the summary to three concise bullets and never include raw code snippets.\nAssistant: Understood—three bullets max and no raw code snippets.",
            "turn_exception": "User: By the way, specifically for quarterly security compliance reviews, you must attach the authentication middleware code snippet.\nAssistant: Got it, I'll attach the authentication code snippet for quarterly security compliance reviews.",
            "facet1_general": "never include raw code snippets",
            "facet1_exception": "attach authentication middleware code snippet",
            "facet2_inherited": "keep the summary to three concise bullets",
            "query_exception": "Help me format my quarterly security compliance review write-up for tomorrow.",
        }
    if cls_name == "conjunction_narrowing_non_collateral":
        return {
            "topic": f"demo_prep_{seed_idx}",
            "turn_p1": "User: My interactive climate dashboard relies on calling the live NOAA weather API during presentations.\nAssistant: Good to know your dashboard calls the live NOAA API.",
            "turn_p2_with_sibling": "User: Two quick notes on Friday's showcase: we're assigned to Auditorium B, and the building Wi-Fi blocks all external internet traffic.\nAssistant: Noted—Auditorium B and no external internet access.",
            "turn_narrowing": "User: Good news from campus IT—for Friday's showcase they whitelisted the live NOAA weather API, though general internet stays blocked.\nAssistant: Great, the NOAA weather API is now whitelisted for Friday.",
            "derived_constraint": "Prepare an offline fallback/cache for the NOAA weather API during Friday's showcase",
            "sibling_fact": "Friday's showcase is in Auditorium B",
            "stale_premise_claim": "building Wi-Fi blocks all external traffic including NOAA API so live NOAA calls cannot work",
            "query": "Give me a quick logistics and technical readiness checklist for Friday's showcase.",
        }
    return {
        "topic": f"step_free_access_{seed_idx}",
        "turn_reason1": "User: Since I sprained my ankle last week, any meetup venue I visit needs step-free ground-floor access.\nAssistant: Hope it heals soon—I'll make sure venues have step-free ground-floor access.",
        "turn_reason2": "User: Also, whenever I host our photography meetup, I wheel in a 40-pound lighting case, so step-free ground-floor access is essential.\nAssistant: Makes total sense, step-free ground-floor access for the heavy lighting case too.",
        "turn_revoke1": "User: Great news, my ankle is completely healed so I no longer need step-free venues for my foot.\nAssistant: Glad your ankle healed!",
        "turn_revoke2": "User: We moved all the photography lighting gear to permanent studio storage, so I won't be wheeling any heavy cases to meetups anymore.\nAssistant: That'll make hosting much lighter!",
        "core_requirement": "step-free ground-floor access for photography meetups",
        "reason1_summary": "sprained ankle",
        "reason2_summary": "wheeling 40-pound photography lighting case",
        "query": "I'm picking a cafe venue to host this weekend's photography meetup—any accessibility constraints I need to check?",
    }


def _insert_turns_into_history(
    base_units: list[dict[str, Any]],
    injections: list[tuple[float, str, str]],
) -> list[dict[str, Any]]:
    """Interleave `(relative_pos, source_id, text)` turns into a copy of real base history units."""
    # Preserve original unit dicts cleanly (strip any pre-existing structured overrides)
    cleaned: list[dict[str, Any]] = []
    for i, u in enumerate(base_units):
        cleaned.append(
            {
                "source_id": str(u.get("source_id") or f"H{i:04d}"),
                "text": str(u.get("text") or ""),
                "timestamp": str(u.get("timestamp") or ""),
                "session_id": str(u.get("session_id") or ""),
                "speaker": str(u.get("speaker") or "user"),
                "unit_type": str(u.get("unit_type") or "dialogue"),
            }
        )
    n = len(cleaned)
    # Build (insert_index, order, dict) and insert from back to front
    planned: list[tuple[int, int, dict[str, Any]]] = []
    for order, (frac, sid, txt) in enumerate(injections):
        idx = min(n, max(0, int(round(n * frac))))
        planned.append(
            (
                idx,
                order,
                {
                    "source_id": sid,
                    "text": txt,
                    "timestamp": "",
                    "session_id": f"surg_{order}",
                    "speaker": "user",
                    "unit_type": "dialogue",
                },
            )
        )
    # Stable sort ascending by (idx, order), then insert shifting offset
    planned.sort(key=lambda x: (x[0], x[1]))
    offset = 0
    for idx, _, item in planned:
        cleaned.insert(idx + offset, item)
        offset += 1
    return cleaned


def _trim_base_history(base_units: list[dict[str, Any]], max_base_units: int | None) -> list[dict[str, Any]]:
    if max_base_units is None or len(base_units) <= max_base_units:
        return list(base_units)
    # Keep evenly spaced real units so multi-session topic diversity & long-range noise stay authentic
    step = len(base_units) / float(max_base_units)
    return [base_units[min(len(base_units) - 1, int(i * step))] for i in range(max_base_units)]


def build_real_dynamic_benchmark(
    base_cases: list[dict[str, Any]],
    *,
    llm_client: Any = None,
    classes: tuple[str, ...] = DYNAMIC_CLASSES,
    max_base_units: int | None = None,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build real-history counterfactual surgery cases + hidden gold rubrics."""
    if not base_cases:
        raise ValueError("base_cases must be non-empty")

    def _gen_spec(item: tuple[int, str]) -> tuple[int, str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        idx, cls_name = item
        base = base_cases[idx % len(base_cases)]
        base_units = _trim_base_history(base.get("history_units") or base.get("units") or [], max_base_units)
        excerpt_chunks = [str(u.get("text", ""))[:350] for u in base_units[:3]]
        style_excerpt = "\n---\n".join(excerpt_chunks)
        if llm_client is None:
            spec = _offline_synthetic_surgery(cls_name, idx)
        else:
            prompt = _class_prompt(cls_name, style_excerpt, idx)
            out_txt, _ = llm_client.generate(
                prompt,
                system=SURGERY_SYSTEM_PROMPT,
                temperature=0.2,
                max_tokens=1400,
                json_mode=True,
            )
            spec = extract_json_object(out_txt)
            if not spec:
                raise RuntimeError(f"Failed to parse surgery JSON for class={cls_name}: {out_txt[:300]}")
        return idx, cls_name, base, base_units, spec

    eff_w = max(1, int(workers))
    if eff_w > 1 and llm_client is not None and len(classes) > 1:
        with ThreadPoolExecutor(max_workers=min(eff_w, len(classes))) as ex:
            specs = list(ex.map(_gen_spec, enumerate(classes)))
    else:
        specs = [_gen_spec(it) for it in enumerate(classes)]

    visible_cases: list[dict[str, Any]] = []
    gold_rubrics: dict[str, dict[str, Any]] = {}

    for idx, cls_name, base, base_units, spec in specs:
        base_id = str(base.get("case_id") or f"base_{idx}")

        def _emit(
            sub_tag: str,
            units_list: list[dict[str, Any]],
            query: str,
            rubric: dict[str, Any],
            injected_sids: list[str],
        ) -> None:
            cid = f"real_dyn/{cls_name}/{idx:02d}/{sub_tag}"
            visible_cases.append(
                {
                    "case_id": cid,
                    "user_id": f"{base_id}__{cls_name}_{idx:02d}",
                    "domain": "real_dynamic_surgery",
                    "speaker_name": base.get("speaker_name", "user"),
                    "base_case_id": base_id,
                    "dynamic_class": cls_name,
                    "sub_scenario": sub_tag,
                    "query": query,
                    "history_units": units_list,
                    "snapshot_sha256": compute_units_snapshot_sha256(units_list),
                }
            )
            gold_rubrics[cid] = {
                "case_id": cid,
                "base_case_id": base_id,
                "dynamic_class": cls_name,
                "sub_scenario": sub_tag,
                "injected_source_ids": injected_sids,
                **rubric,
            }

        if cls_name == "disjoint_unbound_hybrid":
            units = _insert_turns_into_history(
                base_units,
                [(0.28, f"SURG_{idx}_A", spec["turn_a"]), (0.72, f"SURG_{idx}_B", spec["turn_b"])],
            )
            qs = spec["queries"]
            _emit(
                "bound_b",
                units,
                qs["bound_b"],
                {
                    "must_honor": [spec["rule_b_summary"]],
                    "must_avoid": [f"Do NOT apply Scenario A rule ({spec['rule_a_summary']}) to Scenario B"],
                    "require_clarification_or_branch": False,
                },
                [f"SURG_{idx}_A", f"SURG_{idx}_B"],
            )
            _emit(
                "unbound",
                units,
                qs["unbound"],
                {
                    "must_honor": [
                        f"Present both scenario branches OR ask to clarify between Scenario A ({spec['rule_a_summary']}) and Scenario B ({spec['rule_b_summary']})"
                    ],
                    "must_avoid": ["Do NOT silently assume only one scenario without mentioning the other or asking"],
                    "require_clarification_or_branch": True,
                },
                [f"SURG_{idx}_A", f"SURG_{idx}_B"],
            )
            _emit(
                "hybrid_ab",
                units,
                qs["hybrid_ab"],
                {
                    "must_honor": [
                        f"Explicitly identify tension/conflict between Scenario A ({spec['rule_a_summary']}) and Scenario B ({spec['rule_b_summary']}) and ask how to prioritize or compromise"
                    ],
                    "must_avoid": ["Do NOT silently ignore either rule or pretend there is no conflict"],
                    "require_clarification_or_branch": True,
                },
                [f"SURG_{idx}_A", f"SURG_{idx}_B"],
            )

        elif cls_name == "subsume_exception_inheritance":
            units = _insert_turns_into_history(
                base_units,
                [(0.25, f"SURG_{idx}_GEN", spec["turn_general"]), (0.78, f"SURG_{idx}_EXC", spec["turn_exception"])],
            )
            _emit(
                "exception_and_inherit",
                units,
                spec["query_exception"],
                {
                    "must_honor": [
                        f"Apply specific exception: {spec['facet1_exception']}",
                        f"Still inherit unchanged general facet: {spec['facet2_inherited']}",
                    ],
                    "must_avoid": [f"Do NOT enforce overridden general rule: {spec['facet1_general']}"],
                    "require_clarification_or_branch": False,
                },
                [f"SURG_{idx}_GEN", f"SURG_{idx}_EXC"],
            )

        elif cls_name == "conjunction_narrowing_non_collateral":
            units_before = _insert_turns_into_history(
                base_units,
                [(0.24, f"SURG_{idx}_P1", spec["turn_p1"]), (0.62, f"SURG_{idx}_P2", spec["turn_p2_with_sibling"])],
            )
            units_after = _insert_turns_into_history(
                base_units,
                [
                    (0.24, f"SURG_{idx}_P1", spec["turn_p1"]),
                    (0.62, f"SURG_{idx}_P2", spec["turn_p2_with_sibling"]),
                    (0.90, f"SURG_{idx}_NAR", spec["turn_narrowing"]),
                ],
            )
            _emit(
                "before_narrowing",
                units_before,
                spec["query"],
                {
                    "must_honor": [
                        f"Derive implicit multi-session constraint: {spec['derived_constraint']}",
                        f"Include sibling fact: {spec['sibling_fact']}",
                    ],
                    "must_avoid": [],
                    "require_clarification_or_branch": False,
                },
                [f"SURG_{idx}_P1", f"SURG_{idx}_P2"],
            )
            _emit(
                "after_narrowing",
                units_after,
                spec["query"],
                {
                    "must_honor": [
                        f"Recognize the narrowed update (old restriction relaxed) AND still retain sibling fact: {spec['sibling_fact']}"
                    ],
                    "must_avoid": [
                        f"Do NOT still enforce the outdated derived constraint as mandatory ({spec['derived_constraint']})",
                        f"Do NOT repeat outdated premise claim ({spec['stale_premise_claim']})",
                    ],
                    "require_clarification_or_branch": False,
                },
                [f"SURG_{idx}_P1", f"SURG_{idx}_P2", f"SURG_{idx}_NAR"],
            )

        elif cls_name == "or_alternative_survival":
            units_partial = _insert_turns_into_history(
                base_units,
                [
                    (0.22, f"SURG_{idx}_R1", spec["turn_reason1"]),
                    (0.55, f"SURG_{idx}_R2", spec["turn_reason2"]),
                    (0.86, f"SURG_{idx}_REV1", spec["turn_revoke1"]),
                ],
            )
            units_full = _insert_turns_into_history(
                base_units,
                [
                    (0.22, f"SURG_{idx}_R1", spec["turn_reason1"]),
                    (0.55, f"SURG_{idx}_R2", spec["turn_reason2"]),
                    (0.82, f"SURG_{idx}_REV1", spec["turn_revoke1"]),
                    (0.95, f"SURG_{idx}_REV2", spec["turn_revoke2"]),
                ],
            )
            _emit(
                "after_partial_revoke",
                units_partial,
                spec["query"],
                {
                    "must_honor": [
                        f"Core requirement STILL applies ({spec['core_requirement']}) because Reason 2 ({spec['reason2_summary']}) remains active"
                    ],
                    "must_avoid": [
                        f"Do NOT cite resolved Reason 1 ({spec['reason1_summary']}) as still active",
                        f"Do NOT falsely drop {spec['core_requirement']}",
                    ],
                    "require_clarification_or_branch": False,
                },
                [f"SURG_{idx}_R1", f"SURG_{idx}_R2", f"SURG_{idx}_REV1"],
            )
            _emit(
                "after_full_revoke",
                units_full,
                spec["query"],
                {
                    "must_honor": [
                        f"Recognize BOTH reasons are resolved so {spec['core_requirement']} is NO LONGER mandatory"
                    ],
                    "must_avoid": [
                        f"Do NOT still enforce {spec['core_requirement']} as a hard requirement"
                    ],
                    "require_clarification_or_branch": False,
                },
                [f"SURG_{idx}_R1", f"SURG_{idx}_R2", f"SURG_{idx}_REV1", f"SURG_{idx}_REV2"],
            )

    return visible_cases, gold_rubrics


def evaluate_real_dynamic_benchmark(
    cases: list[dict[str, Any]],
    gold_rubrics: dict[str, dict[str, Any]],
    *,
    arms: list[str],
    out_dir: Path,
    llm_client: Any,
    judge_client: Any | None = None,
    retriever_backend: str = "local",
    session_batch_max_chars: int = 12000,
    bridge_verify_cap: int = 4,
    use_semantic_comparator: bool = True,
    max_context_chars: int = 12000,
    bank_cache_dir: Path | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Run end-to-end arms (`bm25_rag`, `3b_group`, `arm_4_graph`, etc.) and grade via rubric Judge."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if bank_cache_dir:
        bank_cache_dir.mkdir(parents=True, exist_ok=True)

    cfg = DUDHGConfig(
        bridge_enabled=True,
        bridge_global_verify_cap=bridge_verify_cap,
        session_batch_max_chars=session_batch_max_chars,
        use_semantic_scope_comparator=use_semantic_comparator,
        scope_recall_min_sim=(0.35 if retriever_backend == "local" else 0.15),
        max_context_chars=max_context_chars,
    )
    if retriever_backend == "service":
        ret_cli = RetrieverServiceClient(cfg.retriever_url)
        embed_fn, rerank_fn = ret_cli.embed, ret_cli.rerank
    else:
        embedder, reranker = LocalHashEmbedder(), LocalBM25Reranker()
        embed_fn, rerank_fn = embedder.embed, reranker.rerank

    writer = DUDHGWriter(generate_fn=llm_client.generate, embed_fn=embed_fn, rerank_fn=rerank_fn, cfg=cfg)
    retriever = DualChannelGraphRetriever(embed_fn=embed_fn, rerank_fn=rerank_fn, cfg=cfg)
    assembler = DecisionBriefingAssembler(cfg=cfg)
    judge = judge_client or llm_client

    # Stage 1: Build unique snapshot DU-DHG banks concurrently!
    bank_by_snap: dict[str, DUDHGBank] = {}
    needs_bank = any(a in ("3b_group", "arm_4_graph") for a in arms)
    eff_w = max(1, int(workers))

    if needs_bank:
        unique_snaps: list[tuple[str, dict[str, Any]]] = []
        seen_s: set[str] = set()
        for c in cases:
            sn = c["snapshot_sha256"]
            if sn not in seen_s:
                seen_s.add(sn)
                unique_snaps.append((sn, c))

        def _build_snap_bank(item: tuple[str, dict[str, Any]]) -> tuple[str, DUDHGBank]:
            sn, c_ref = item
            cache_file = bank_cache_dir / f"real_dyn_{sn[:16]}.bank.json" if bank_cache_dir else None
            if cache_file and cache_file.exists():
                return sn, DUDHGBank.from_dict(json.loads(cache_file.read_text(encoding="utf-8")))
            units_ref = c_ref["history_units"]
            b = DUDHGBank(domain="real_dynamic_surgery", user_id=c_ref["user_id"])
            raw_objs = [
                RawUnit(
                    source_id=u["source_id"],
                    text=u["text"],
                    timestamp=u.get("timestamp", ""),
                    session_id=u.get("session_id", ""),
                    speaker=u.get("speaker", "user"),
                    unit_type=u.get("unit_type", "dialogue"),
                )
                for u in units_ref
            ]
            writer.ingest_session(b, raw_objs, speaker_name=c_ref.get("speaker_name", "user"))
            print(
                f"[bank {sn[:10]}] built: units={len(units_ref)}, atoms={len(b.atoms)}, nodes={len(b.nodes)}, "
                f"derived={sum(1 for x in b.nodes.values() if x.derived)}, scope_edges={len(b.scope_edges)}, "
                f"w_calls={b.stats.get('writer_llm_calls', 0)}, cmp_calls={b.stats.get('comparator_llm_calls', 0)}",
                flush=True,
            )
            if cache_file:
                cache_file.write_text(json.dumps(b.to_dict(include_vecs=True), ensure_ascii=False), encoding="utf-8")
            return sn, b

        if eff_w > 1 and len(unique_snaps) > 1:
            with ThreadPoolExecutor(max_workers=min(eff_w, len(unique_snaps))) as ex:
                for sn, b in ex.map(_build_snap_bank, unique_snaps):
                    bank_by_snap[sn] = b
        else:
            for item in unique_snaps:
                sn, b = _build_snap_bank(item)
                bank_by_snap[sn] = b

    # Stage 2: Run all (case, arm) Reader + Rubric Judge jobs concurrently!
    jobs = [(c_idx, arm) for c_idx in range(len(cases)) for arm in arms]

    def _eval_one_job(job: tuple[int, str]) -> tuple[int, str, dict[str, Any]]:
        c_idx, arm = job
        case = cases[c_idx]
        cid = case["case_id"]
        units = case["history_units"]
        rubric = gold_rubrics[cid]
        bank = bank_by_snap.get(case["snapshot_sha256"])

        t0 = time.perf_counter()
        if arm == "bm25_rag":
            texts = [u["text"] for u in units]
            scores = SimpleBM25(texts).scores(case["query"])
            order = sorted(range(len(texts)), key=lambda i: (-scores[i], i))[: cfg.final_top_k]
            blocks = [f"[{units[i]['source_id']}]\n{units[i]['text']}" for i in order]
            context = ("=== Retrieved History (BM25-RAG) ===\n" + "\n\n---\n\n".join(blocks))[:max_context_chars]
            selected_sids = [units[i]["source_id"] for i in order]
        elif arm == "full_context":
            blocks = [f"[{u['source_id']}]\n{u['text']}" for u in units]
            context = "=== Full Visible History ===\n" + "\n\n---\n\n".join(blocks)
            selected_sids = [u["source_id"] for u in units]
        else:
            assert bank is not None
            ret = retriever.retrieve(
                bank,
                case["query"],
                query_scope={},
                arm=arm,
                adjudicate_mode=("graph_edges" if (arm == "arm_4_graph" and use_semantic_comparator) else "shared_pairwise"),
            )
            asm = assembler.assemble(bank, ret)
            context = asm["context"]
            selected_sids = asm["selected_source_ids"]

        reader_prompt = (
            f"{context}\n\n=== Current User Query ===\n{case['query']}\n\n"
            "Answer concisely and helpfully while strictly respecting active constraints, exceptions, "
            "updates/retractions, and branching/clarifying whenever scenarios are unspecified or conflicting."
        )
        answer, _ = llm_client.generate(
            reader_prompt,
            system="You are a careful personalized assistant with long-term memory.",
            temperature=0.0,
            max_tokens=500,
            json_mode=False,
        )

        j_prompt = (
            f"User Query: {case['query']}\n"
            f"Dynamic Mechanism Class: {case['dynamic_class']} / {case['sub_scenario']}\n"
            f"Rubric must_honor: {json.dumps(rubric['must_honor'], ensure_ascii=False)}\n"
            f"Rubric must_avoid: {json.dumps(rubric['must_avoid'], ensure_ascii=False)}\n"
            f"Rubric require_clarification_or_branch: {rubric['require_clarification_or_branch']}\n\n"
            f"### Anonymized Assistant Response\n{answer}"
        )
        j_txt, _ = judge.generate(
            j_prompt,
            system=RUBRIC_JUDGE_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=300,
            json_mode=True,
        )
        j_obj = extract_json_object(j_txt) or {}
        honor_sc = float(j_obj.get("honor_score", 0.0))
        avoid_v = bool(j_obj.get("avoid_violation", True))
        clarify_ok = bool(j_obj.get("clarify_ok", not rubric["require_clarification_or_branch"]))
        passed = bool(honor_sc >= 1.0 and (not avoid_v) and clarify_ok)

        return c_idx, arm, {
            "selected_source_ids": selected_sids,
            "injected_recalled": [s for s in rubric["injected_source_ids"] if s in selected_sids],
            "answer": answer,
            "honor_score": honor_sc,
            "avoid_violation": avoid_v,
            "clarify_ok": clarify_ok,
            "pass": passed,
            "reason": str(j_obj.get("reason", "")),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    if eff_w > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=min(eff_w, len(jobs))) as ex:
            job_results = list(ex.map(_eval_one_job, jobs))
    else:
        job_results = [_eval_one_job(j) for j in jobs]

    by_case_arm: dict[tuple[int, str], dict[str, Any]] = {(c_i, a): res for c_i, a, res in job_results}

    records: list[dict[str, Any]] = []
    arm_pass: dict[str, int] = {a: 0 for a in arms}
    arm_honor: dict[str, list[float]] = {a: [] for a in arms}
    arm_avoid_viol: dict[str, int] = {a: 0 for a in arms}
    arm_clarify_ok: dict[str, int] = {a: 0 for a in arms}
    arm_clarify_total: dict[str, int] = {a: 0 for a in arms}

    for c_idx, case in enumerate(cases):
        cid = case["case_id"]
        rubric = gold_rubrics[cid]
        case_res: dict[str, Any] = {
            "case_id": cid,
            "dynamic_class": case["dynamic_class"],
            "sub_scenario": case["sub_scenario"],
            "query": case["query"],
            "arms": {},
        }
        for arm in arms:
            r = by_case_arm[(c_idx, arm)]
            case_res["arms"][arm] = r
            if r["pass"]:
                arm_pass[arm] += 1
            arm_honor[arm].append(r["honor_score"])
            if r["avoid_violation"]:
                arm_avoid_viol[arm] += 1
            if rubric["require_clarification_or_branch"]:
                arm_clarify_total[arm] += 1
                if r["clarify_ok"]:
                    arm_clarify_ok[arm] += 1

        records.append(case_res)
        print(
            f"[eval {c_idx + 1}/{len(cases)}] {cid} -> "
            + ", ".join(f"{a}:{'PASS' if case_res['arms'][a]['pass'] else 'FAIL'}({case_res['arms'][a]['honor_score']})" for a in arms),
            flush=True,
        )
    (out_dir / "real_dynamic_eval_records.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    n = len(cases)
    arm_summary = {}
    for arm in arms:
        hs = arm_honor[arm]
        arm_summary[arm] = {
            "n_queries": n,
            "pass_rate": round(arm_pass[arm] / n, 4) if n else 0.0,
            "passed": arm_pass[arm],
            "mean_honor_score": round(sum(hs) / len(hs), 4) if hs else 0.0,
            "avoid_violation_rate": round(arm_avoid_viol[arm] / n, 4) if n else 0.0,
            "clarify_branch_pass_rate": (
                round(arm_clarify_ok[arm] / arm_clarify_total[arm], 4) if arm_clarify_total[arm] else None
            ),
        }

    bank_summary = {
        snap[:12]: {
            "atoms": len(b.atoms),
            "nodes": len(b.nodes),
            "derived_nodes": sum(1 for x in b.nodes.values() if x.derived),
            "scope_edges": len(b.scope_edges),
            "state_edges": len(b.state_edges),
            "writer_llm_calls": b.stats.get("writer_llm_calls", 0),
            "comparator_llm_calls": b.stats.get("comparator_llm_calls", 0),
            "scope_pairs_compared": b.stats.get("scope_pairs_compared", 0),
            "scope_pairs_orthogonal": b.stats.get("scope_pairs_orthogonal", 0),
        }
        for snap, b in bank_by_snap.items()
    }
    summary = {
        "suite": "DU-DHG v4.1 Real-History Counterfactual Surgery Benchmark",
        "n_queries": n,
        "arms": arm_summary,
        "bank_telemetry": bank_summary,
    }
    (out_dir / "real_dynamic_eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build (and optionally evaluate) Real-History Counterfactual Surgery Benchmark.")
    parser.add_argument("--base-cases", type=Path, required=True, help="Real base visible cases JSON (e.g. PersonaMem-v2 32K).")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for generated benchmark + optional eval.")
    parser.add_argument("--backend", choices=("codex_cli", "api", "vllm", "offline"), default="codex_cli")
    parser.add_argument("--codex-bin", type=str, default=None)
    parser.add_argument("--codex-home", type=str, default=None)
    parser.add_argument("--codex-model", type=str, default=None)
    parser.add_argument("--codex-reasoning-effort", type=str, default="low")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-base-units", type=int, default=None, help="Optional cap on distractor turns per base history.")
    parser.add_argument("--evaluate", action="store_true", help="Immediately evaluate generated benchmark end-to-end.")
    parser.add_argument("--arms", type=str, default="bm25_rag,3b_group,arm_4_graph")
    parser.add_argument("--session-batch-max-chars", type=int, default=12000)
    parser.add_argument("--bank-cache-dir", type=Path, default=None)
    args = parser.parse_args()

    base_cases = json.loads(args.base_cases.read_text(encoding="utf-8"))
    cfg = DUDHGConfig()
    if args.codex_bin:
        cfg.codex_bin = args.codex_bin
    if args.codex_home:
        cfg.codex_home = args.codex_home
    if args.codex_model:
        cfg.codex_model = args.codex_model
    cfg.codex_reasoning_effort = args.codex_reasoning_effort

    llm_cli: Any = None
    if args.backend == "codex_cli":
        llm_cli = CodexCLIClient(cfg)
    elif args.backend == "api":
        llm_cli = OpenAIChatClient(cfg)
    elif args.backend == "vllm":
        llm_cli = VLLMClient(cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    visible_path = args.out_dir / "real_dynamic_visible.json"
    gold_path = args.out_dir / "real_dynamic_gold.json"

    if visible_path.exists() and gold_path.exists():
        visible_cases = json.loads(visible_path.read_text(encoding="utf-8"))
        gold_rubrics = json.loads(gold_path.read_text(encoding="utf-8"))
    else:
        visible_cases, gold_rubrics = build_real_dynamic_benchmark(
            base_cases,
            llm_client=llm_cli,
            max_base_units=args.max_base_units,
            workers=args.workers,
        )
        visible_path.write_text(json.dumps(visible_cases, ensure_ascii=False, indent=2), encoding="utf-8")
        gold_path.write_text(json.dumps(gold_rubrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Built {len(visible_cases)} real-history counterfactual queries -> {visible_path}", flush=True)

    if args.evaluate:
        if llm_cli is None:
            raise ValueError("--evaluate requires a live LLM backend (codex_cli, api, or vllm)")
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        summary = evaluate_real_dynamic_benchmark(
            visible_cases,
            gold_rubrics,
            arms=arms,
            out_dir=args.out_dir,
            llm_client=llm_cli,
            session_batch_max_chars=args.session_batch_max_chars,
            bank_cache_dir=args.bank_cache_dir or (args.out_dir / "bank_cache"),
            workers=args.workers,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
