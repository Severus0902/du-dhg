"""Zero-LLM-Cost Context Assembler & End-of-Context Decision Briefing.

Projects both verbatim non-collateral L0 evidence AND structured L2 adjudication state
right above the user's question so even 8B readers accurately honor:
  - Active Hard Constraints & Active User Preferences (with provenance & c(v))
  - Unresolved Same-Slot Conflicts (explicitly instructing Reader to clarify!)
  - Conditional Branches for Unbound Scopes (explicitly presenting branches / clarifying!)
  - Withdrawn / Forgotten Preferences (DO NOT APPLY)
  - Third-Party / Companion Mentions (BELONG TO OTHERS, NOT THE USER)
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .config import DUDHGConfig
from .prompts import READER_ADJUDICATION_RULE
from .retriever import RetrievalResult
from .schema import DUDHGBank, raw_fact_spans

TokenCountFn = Callable[[str], int]


def resolve_non_collateral_unit_text(bank: DUDHGBank, source_id: str) -> tuple[str, bool]:
    """Render verbatim L0 text while hiding only retired atoms/spans (preserving surviving siblings!)."""
    raw = bank.raw_by_id.get(source_id)
    if raw is None:
        return "", True
    if source_id in bank.revoked_units or source_id in bank.superseded_units:
        return "", True

    retired_spans = bank.unit_meta.get(source_id, {}).get("retired_spans", {})
    if retired_spans:
        live = [sp for sp in raw_fact_spans(raw.text, bank.domain) if sp not in retired_spans]
        return "\n".join(live), True

    atom_ids = bank.atoms_by_source.get(source_id, [])
    if not atom_ids:
        return raw.text, False

    atoms = [bank.atoms[aid] for aid in atom_ids if aid in bank.atoms]
    active = [a for a in atoms if a.status == "active"]
    # Unified DU-DHG v4 L0 rendering invariant:
    # Return verbatim L0 raw.text iff EVERY atom in this unit is active AND untouched (version == 1).
    # If ANY atom was retracted or narrowed (version > 1), render ONLY surviving active atoms'
    # latest propositions—guaranteeing zero collateral deletion AND zero stale raw text leakage!
    if len(active) == len(atoms) and all(a.version == 1 and not a.narrowed for a in atoms):
        return raw.text, False
    if not active:
        return "", True
    lines: list[str] = []
    for a in active:
        if (a.version > 1 or a.narrowed) and a.overridden_by:
            lines.append(f"{a.proposition} [v{a.version}, updated by {a.overridden_by}]")
        else:
            lines.append(a.proposition)
    return "\n".join(lines), True


class DecisionBriefingAssembler:
    """Deterministic (0 extra LLM calls) context & Decision Briefing builder."""

    def __init__(self, cfg: DUDHGConfig | None = None):
        self.cfg = cfg or DUDHGConfig()

    def assemble(
        self,
        bank: DUDHGBank,
        retrieval: RetrievalResult,
        *,
        include_briefing: bool = True,
        include_reader_rule: bool = True,
        token_count_fn: TokenCountFn | None = None,
    ) -> dict[str, Any]:
        selected_blocks: list[dict[str, Any]] = []
        brief_withdrawn: list[str] = []
        brief_non_user: list[str] = []
        seen_w: set[str] = set()
        seen_nu: set[str] = set()

        for rank_pos, sid in enumerate(retrieval.ranked_raw_sids):
            raw = bank.raw_by_id.get(sid)
            if raw is None:
                continue
            sc = retrieval.raw_scores.get(sid, 0.0)
            aids = bank.atoms_by_source.get(sid, [])
            atoms = [bank.atoms[aid] for aid in aids if aid in bank.atoms]
            itype = bank.unit_meta.get(sid, {}).get("interaction_type", "")

            # 1. Withdrawal turn handling (relevance-gated)
            if itype == "withdrawal_request" or any(a.is_withdrawal for a in atoms):
                if rank_pos < self.cfg.withdrawn_keep_max_rank or sc >= self.cfg.withdrawn_keep_min_score:
                    w_atom = next((a for a in atoms if a.is_withdrawal), None)
                    fscope = (w_atom.forbidden_scope if w_atom else "") or raw.text.split("\n")[0][:180]
                    selected_blocks.append(
                        {
                            "source_id": sid,
                            "kind": "withdrawal",
                            "text": f"[Withdrawn Preference Record | {sid}]\nConstraint: {fscope}\n{raw.text}",
                        }
                    )
                    if sid not in seen_w:
                        seen_w.add(sid)
                        brief_withdrawn.append(f"- [{sid}] {fscope}")
                continue

            # 2. Third-party / companion ownership guard
            non_self = [a for a in atoms if a.owner in ("other_in_text", "companion") and a.status == "active"]
            active_self = [a for a in atoms if a.owner == "self" and a.status == "active" and not a.is_withdrawal]
            if itype == "third_party_text_task" or (non_self and not active_self):
                names = ", ".join(sorted({a.owner_name for a in non_self}) or ["another person"])
                fscope = non_self[0].forbidden_scope if non_self else "Third-party content; NOT the user."
                selected_blocks.append(
                    {
                        "source_id": sid,
                        "kind": "third_party",
                        "text": f"[Third-Party Text ({names}) | {sid} — NOT the user's preference]\nConstraint: {fscope}",
                    }
                )
                if sid not in seen_nu:
                    seen_nu.add(sid)
                    brief_non_user.append(f"- [{sid} | Third-Party: {names}] {fscope}")
                continue

            # 3. Active self / surviving partial-turn facts (non-collateral!)
            rendered_text, was_partial = resolve_non_collateral_unit_text(bank, sid)
            if not rendered_text:
                # If whole unit was revoked, surface the revocation constraint if relevant
                if sid in bank.revoked_units and rank_pos < self.cfg.withdrawn_keep_max_rank:
                    rev = bank.revoked_units[sid]
                    rb = rev.get("revoked_by", sid)
                    fscope = rev.get("forbidden_scope") or rev.get("reason") or "Preference revoked."
                    if rb not in seen_w:
                        seen_w.add(rb)
                        brief_withdrawn.append(f"- [{rb} revokes {sid}] {fscope}")
                continue

            tag = f"[{sid} | partial surviving facts]" if was_partial else f"[{sid}]"
            selected_blocks.append({"source_id": sid, "kind": "active", "text": f"{tag}\n{rendered_text}"})

        # Build end-of-context Decision Briefing from AdjudicationResult
        adj = retrieval.adjudication
        brief_sections: list[str] = []

        if adj.active_hard:
            lines = [
                f"- [{n.node_id} | score={n.support_score:.2f} | src={','.join(bank.source_ids_for_node(n.node_id)[:4])}] {n.proposition[:160]}"
                for n in adj.active_hard[: self.cfg.briefing_max_active]
            ]
            brief_sections.append("Active Hard Constraints (MUST SATISFY):\n" + "\n".join(lines))

        if adj.active_soft:
            lines = [
                f"- [{n.node_id} | score={n.support_score:.2f} | src={','.join(bank.source_ids_for_node(n.node_id)[:4])}] {n.proposition[:160]}"
                for n in adj.active_soft[: self.cfg.briefing_max_active]
            ]
            brief_sections.append("Active User Preferences (Verified Self):\n" + "\n".join(lines))

        if adj.clarify_conflicts:
            lines = [
                f"- CONFLICT ({u.node_id} vs {v.node_id} | {reason}):\n"
                f"    Option A [{u.scope}]: {u.proposition}\n"
                f"    Option B [{v.scope}]: {v.proposition}"
                for u, v, reason in adj.clarify_conflicts[: self.cfg.briefing_max_conflicts]
            ]
            brief_sections.append("Unresolved Conflicts (MUST CLARIFY — DO NOT SILENTLY OVERWRITE):\n" + "\n".join(lines))

        if adj.conditional_branches:
            lines = [
                f"- [{n.node_id} | scope={n.scope} | score={n.support_score:.2f}] {n.proposition}"
                for n in adj.conditional_branches[: self.cfg.briefing_max_branches]
            ]
            brief_sections.append("Conditional Branches (Unbound Scope — Present Branches or Clarify):\n" + "\n".join(lines))

        if brief_withdrawn:
            brief_sections.append(
                "Withdrawn / Forgotten Preferences (DO NOT APPLY):\n"
                + "\n".join(brief_withdrawn[: self.cfg.briefing_max_withdrawn])
            )

        if brief_non_user:
            brief_sections.append(
                "Third-Party / Companion Mentions (BELONG TO OTHERS, NOT THE USER):\n"
                + "\n".join(brief_non_user[: self.cfg.briefing_max_non_user])
            )

        briefing_str = (
            "=== Query-Matched Decision Briefing ===\n" + "\n\n".join(brief_sections)
            if brief_sections
            else ""
        )

        # CRITICAL BUDGET PROTECTION: reserve full space for end-of-context Decision Briefing
        # and Reader Rule FIRST, then pack verbatim history blocks cleanly into the remaining budget
        # so the briefing right above the user's question is NEVER clipped!
        tail_parts: list[str] = []
        if include_briefing and briefing_str:
            tail_parts.append(briefing_str)
        if include_reader_rule:
            tail_parts.append(READER_ADJUDICATION_RULE)
        tail_str = "\n\n".join(tail_parts)

        history_header = "=== Retrieved Evidence History ===\n"
        packed_blocks: list[str] = []
        packed_sids: list[str] = []
        evidence_budget_exceeded = False

        if self.cfg.max_context_tokens is not None and token_count_fn is not None:
            # Real token-budget packing (e.g., 1.5K / 3K / 6K operating points) verifying the
            # COMPLETE CONCATENATED STRING (`history + tail`) against `tok_budget`—never summing
            # disjoint segment counts or leaving unverified over-budget tail sections!
            tok_budget = self.cfg.max_context_tokens
            active_tail = list(tail_parts)

            def _render_candidate(blocks_list: list[str], tail_list: list[str]) -> str:
                h_str = (
                    history_header + "\n\n---\n\n".join(blocks_list)
                    if blocks_list
                    else history_header + "(No active historical evidence retrieved.)"
                )
                return "\n\n".join([h_str] + tail_list)

            # If tail alone exceeds `tok_budget`, progressively drop boilerplate / compress tail
            if token_count_fn(_render_candidate([], active_tail)) > tok_budget:
                # 1. Drop reader adjudication boilerplate first if needed
                if include_reader_rule and len(active_tail) > 1:
                    active_tail = active_tail[:-1]
                # 2. If still over budget, trim briefing lines cleanly from lowest priority upward
                if active_tail and token_count_fn(_render_candidate([], active_tail)) > tok_budget:
                    raw_tail = "\n\n".join(active_tail)
                    hi = len(raw_tail)
                    lo = 0
                    best_tail = ""
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        cand_t = [raw_tail[:mid]] if mid > 0 else []
                        if token_count_fn(_render_candidate([], cand_t)) <= tok_budget:
                            best_tail = raw_tail[:mid]
                            lo = mid + 1
                        else:
                            hi = mid - 1
                    active_tail = [best_tail] if best_tail else []

            # Pack history blocks verifying exact merged string token count!
            for b in selected_blocks:
                cand_blocks = packed_blocks + [b["text"]]
                if token_count_fn(_render_candidate(cand_blocks, active_tail)) <= tok_budget:
                    packed_blocks.append(b["text"])
                    packed_sids.append(b["source_id"])
                else:
                    break

            full_context = _render_candidate(packed_blocks, active_tail)
            # Final hard check: if even minimal header alone exceeds tiny budget, trim cleanly to budget
            if token_count_fn(full_context) > tok_budget:
                hi = len(full_context)
                lo = 0
                best_ctx = ""
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if token_count_fn(full_context[:mid]) <= tok_budget:
                        best_ctx = full_context[:mid]
                        lo = mid + 1
                    else:
                        hi = mid - 1
                full_context = best_ctx
                evidence_budget_exceeded = (token_count_fn(full_context) > tok_budget) or (not full_context)
        else:
            history_budget = max(0, self.cfg.max_context_chars - len(tail_str) - len(history_header) - 4)
            used_hist = 0
            for b in selected_blocks:
                b_txt = b["text"]
                sep = 7 if packed_blocks else 0  # len("\n\n---\n\n")
                if used_hist + sep + len(b_txt) <= history_budget:
                    packed_blocks.append(b_txt)
                    packed_sids.append(b["source_id"])
                    used_hist += sep + len(b_txt)
                else:
                    remain = history_budget - used_hist - sep
                    if remain >= 260:
                        packed_blocks.append(b_txt[: remain - 3].rstrip() + "...")
                        packed_sids.append(b["source_id"])
                        used_hist += sep + len(packed_blocks[-1])
                    break
            history_str = (
                history_header + "\n\n---\n\n".join(packed_blocks)
                if packed_blocks
                else history_header + "(No active historical evidence retrieved.)"
            )
            full_context = "\n\n".join([history_str] + tail_parts)

        evidence_tokens = token_count_fn(full_context) if token_count_fn is not None else None
        return {
            "arm": retrieval.arm,
            "context": full_context,
            "briefing": briefing_str,
            "selected_source_ids": packed_sids,
            "needs_clarification": adj.needs_clarification,
            "active_hard_ids": [n.node_id for n in adj.active_hard],
            "active_soft_ids": [n.node_id for n in adj.active_soft],
            "conflict_pairs": [(u.node_id, v.node_id) for u, v, _ in adj.clarify_conflicts],
            "branch_ids": [n.node_id for n in adj.conditional_branches],
            "context_chars": len(full_context),
            "evidence_tokens": evidence_tokens,
            "evidence_budget_exceeded": evidence_budget_exceeded,
        }
