"""Mode-A Offline Writer for du-dhg (Atomic Extraction + Bounded 1-2 Hop Pre-Write Bridging).

Combines:
  1. Non-destructive L0/L1 provenance & revocation guards:
     - Read-only L0 archive, speaker-name consistency guard, 3rd-party junk meta-card filter,
       auto-withdrawal index card, Reranker logit single-target revocation gate with tie-ambiguity guard.
  2. DU-DHG Mode-A Graph Construction:
     - Same-turn independent atomic fact splitting (`V_atom`).
     - Automatic upper conditional promotion (`V_cons`) + 5-way scope relation linking (`E_rel`).
     - Bounded seed-fixed 1-2 projection hop bridging via canonical hubs (`V_hub`), capped at
       `<= K_r + K_r^2` candidates per seed template and a hard global verification budget.
     - Deterministic AND/OR hyperedge maintenance (`E_dep`) on every retraction or partial narrowing.
  3. Training-Based Escalation Hook 1:
     - Optionally logs `(input_prompt, verified_output)` traces for Writer LoRA SFT / distillation.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .config import DUDHGConfig
from .llm_clients import dot_product, extract_json_object
from .maintenance import MaintenanceReport, evaluate_hyperedge, narrow_atom_condition, recompute_node, retract_atom
from .prompts import (
    ATOMIC_WRITER_PROMPT,
    BEHAVIORAL_LOG_DISTILL_HINT,
    BRIDGE_VERIFIER_PROMPT,
    SESSION_BATCH_WRITER_PROMPT,
)
from .schema import (
    EPISTEMIC_TYPES,
    INTERACTION_TYPES,
    OWNER_TYPES,
    RULE_KINDS,
    AtomicFact,
    DUDHGBank,
    ConditionalNode,
    RawUnit,
    ScopeEdge,
    StateEdge,
    SupportHyperedge,
    canonicalize_slot,
    is_comparison_slot,
    is_provenance_grounded,
    is_same_as_speaker,
    is_valid_anchor,
    normalize_key,
    raw_fact_spans,
)
from .scope_algebra import (
    ScopeBatchCompareFn,
    ScopeCompareFn,
    SemanticScopeComparator,
    decide_node_pair_relation,
    recall_scope_candidates,
)

GenerateFn = Callable[..., tuple[str, str]]
EmbedFn = Callable[[list[str]], list[list[float]]]
RerankFn = Callable[[str, list[str], int], list[tuple[int, float]]]


class DUDHGWriter:
    """Causal Mode-A Writer with dependency-injected LLM, Embedding, and Reranker backends."""

    def __init__(
        self,
        *,
        generate_fn: GenerateFn,
        embed_fn: EmbedFn,
        rerank_fn: RerankFn,
        cfg: DUDHGConfig | None = None,
        json_mode: bool = True,
        scope_comparator_fn: ScopeCompareFn | None = None,
        scope_batch_comparator_fn: ScopeBatchCompareFn | None = None,
    ):
        self.generate_fn = generate_fn
        self.embed_fn = embed_fn
        self.rerank_fn = rerank_fn
        self.cfg = cfg or DUDHGConfig()
        self.json_mode = json_mode
        self.scope_comparator = SemanticScopeComparator(
            generate_fn=(generate_fn if self.cfg.use_semantic_scope_comparator else None),
            compare_fn=scope_comparator_fn,
            batch_compare_fn=scope_batch_comparator_fn,
            json_mode=json_mode,
            batch_size=self.cfg.scope_comparator_batch_size,
            use_batch=self.cfg.scope_comparator_use_batch,
        )

    def ingest_session(
        self,
        bank: DUDHGBank,
        units: list[RawUnit | dict[str, Any]],
        *,
        speaker_name: str = "user",
        speaker_aliases: tuple[str, ...] = (),
        structured_override: dict[str, Any] | None = None,
        bridge_verifier_fn: Callable[[AtomicFact, list[AtomicFact], list[str]], dict[str, Any] | None] | None = None,
        checkpoint_cb: Callable[[DUDHGBank], None] | None = None,
    ) -> dict[str, Any]:
        """DU-DHG v4 Module 2 — Session / Window Batch Ingestion (5x-8x fewer offline LLM calls!).

        Chunks consecutive session turns into `<= cfg.session_batch_max_chars` (~1.5K-2K token)
        windows, extracts all 7-field atoms and state edges in ONE LLM call per window while
        preserving cross-turn context, then routes each unit through the exact same version-locked
        maintenance, decoupled scope comparator, and window-capped bounded bridging!
        """
        raw_list = [u if isinstance(u, RawUnit) else RawUnit(**u) for u in units]
        if not raw_list:
            return {"action": "EMPTY_SESSION", "windows": 0, "units_ingested": 0, "atoms_created": [], "nodes_created": []}

        # Partition into `<= session_batch_max_chars` windows
        windows: list[list[RawUnit]] = []
        cur_win: list[RawUnit] = []
        cur_chars = 0
        for r in raw_list:
            r_len = len(r.text) + 40
            if cur_win and (cur_chars + r_len > self.cfg.session_batch_max_chars):
                windows.append(cur_win)
                cur_win = [r]
                cur_chars = r_len
            else:
                cur_win.append(r)
                cur_chars += r_len
        if cur_win:
            windows.append(cur_win)

        all_atoms: list[str] = []
        all_nodes: list[str] = []
        all_derived: list[str] = []
        units_done = 0
        has_log_units = any(r.unit_type == "log" for r in raw_list)

        for win_idx, win in enumerate(windows):
            # Idempotent resume: skip windows whose units are already completely ingested!
            if all((r.source_id in bank.raw_by_id and r.source_id in bank.unit_meta) for r in win):
                units_done += len(win)
                continue
            if structured_override is not None:
                win_obj = structured_override
            else:
                per_unit_cap = max(5500, self.cfg.session_batch_max_chars)
                win_text = "\n\n".join(
                    f"[{r.source_id}]"
                    + (f" (session={r.session_id}, ts={r.timestamp})" if r.session_id else f" ({r.timestamp})")
                    + f":\n{r.text[:per_unit_cap]}"
                    for r in win
                )
                related = self._top_related_atoms(bank, self.embed_fn([win_text[:3000]])[0], k=self.cfg.prewrite_top_atoms)
                atom_lines = (
                    "\n".join(
                        f"- {a.atom_id} [src={a.source_id} | owner={a.owner_group} | status={a.status} v{a.version}]: {a.proposition}"
                        for a in related
                    )
                    or "(None yet)"
                )
                distill_block = f"\n\n{BEHAVIORAL_LOG_DISTILL_HINT}" if has_log_units else ""
                prompt = (
                    f"User Name: {speaker_name}\n"
                    f"Existing Related Active Atoms:\n{atom_lines}{distill_block}\n\n"
                    f"Session Window ({len(win)} units):\n{win_text}\n\n"
                    f"Return valid JSON only."
                )
                out_txt, _ = self.generate_fn(
                    prompt,
                    system=SESSION_BATCH_WRITER_PROMPT,
                    temperature=0.0,
                    max_tokens=2200,
                    json_mode=self.json_mode,
                )
                bank.stats["writer_llm_calls"] = bank.stats.get("writer_llm_calls", 0) + 1
                win_obj = extract_json_object(out_txt) or {"units": []}
                if len(windows) > 1:
                    print(
                        f"  [ingest {bank.user_id}] win {win_idx + 1}/{len(windows)} ({len(win)} units) "
                        f"-> extracted_units={len(win_obj.get('units') or [])}, cmp_calls={bank.stats.get('comparator_llm_calls', 0)}",
                        flush=True,
                    )

            by_rid: dict[str, dict[str, Any]] = {}
            for entry in (win_obj.get("units") or []):
                if isinstance(entry, dict):
                    rid = str(entry.get("raw_id") or entry.get("source_id") or "").strip()
                    if rid:
                        by_rid[rid] = entry

            # Share ONE single bridge verification budget across the entire window!
            win_verify_counter = [0]
            for r in win:
                u_override = by_rid.get(r.source_id) or {"interaction_type": "general_qa", "atoms": [], "state_edges": []}
                with bank.write_lock:
                    res = self._ingest(
                        bank,
                        r,
                        speaker_name=speaker_name,
                        speaker_aliases=speaker_aliases,
                        structured_override=u_override,
                        bridge_verifier_fn=bridge_verifier_fn,
                        shared_verify_counter=win_verify_counter,
                    )
                units_done += 1
                all_atoms.extend(res.get("atoms_created") or [])
                all_nodes.extend(res.get("nodes_created") or [])
                all_derived.extend(res.get("derived_nodes") or [])
            if checkpoint_cb is not None:
                checkpoint_cb(bank)

        bank.stats["sessions_ingested"] = bank.stats.get("sessions_ingested", 0) + 1
        return {
            "action": "SESSION_INGESTED",
            "windows": len(windows),
            "units_ingested": units_done,
            "atoms_created": all_atoms,
            "nodes_created": all_nodes,
            "derived_nodes": all_derived,
        }

    def ingest_unit(
        self,
        bank: DUDHGBank,
        unit: RawUnit | dict[str, Any],
        *,
        speaker_name: str = "user",
        speaker_aliases: tuple[str, ...] = (),
        structured_override: dict[str, Any] | None = None,
        bridge_verifier_fn: Callable[[AtomicFact, list[AtomicFact], list[str]], dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Causally ingest one L0 unit into `bank`.

        `structured_override` allows deterministic unit tests or teacher-annotated replays
        to exercise every graph, revocation, scope, and maintenance rule offline.
        """
        raw = unit if isinstance(unit, RawUnit) else RawUnit(**unit)
        with bank.write_lock:
            return self._ingest(
                bank,
                raw,
                speaker_name=speaker_name,
                speaker_aliases=speaker_aliases,
                structured_override=structured_override,
                bridge_verifier_fn=bridge_verifier_fn,
            )

    def _top_related_atoms(self, bank: DUDHGBank, query_vec: list[float], k: int) -> list[AtomicFact]:
        active = [a for a in bank.atoms.values() if a.status == "active" and a.atom_id in bank.atom_vecs]
        if not active or not query_vec:
            return []
        scored = [(dot_product(bank.atom_vecs[a.atom_id], query_vec), a) for a in active]
        scored.sort(key=lambda x: -x[0])
        return [a for _, a in scored[:k]]

    def _ingest(
        self,
        bank: DUDHGBank,
        raw: RawUnit,
        *,
        speaker_name: str,
        speaker_aliases: tuple[str, ...],
        structured_override: dict[str, Any] | None,
        bridge_verifier_fn: Callable[[AtomicFact, list[AtomicFact], list[str]], dict[str, Any] | None] | None,
        shared_verify_counter: list[int] | None = None,
    ) -> dict[str, Any]:
        sid = raw.source_id
        if sid in bank.raw_by_id and sid in bank.unit_meta:
            return {"action": "ALREADY_INGESTED", "source_id": sid}

        prior_units = list(bank.raw_units)
        prior_sids = {u.source_id for u in prior_units}
        raw_vec = self.embed_fn([raw.text])[0]

        # Step 1: Dual pre-write lookup (Top-k active atoms + recent/similar prior L0 units)
        related_atoms = self._top_related_atoms(bank, raw_vec, k=self.cfg.prewrite_top_atoms)
        cand_l0: list[RawUnit] = []
        seen_l0: set[str] = set()
        for pu in reversed(prior_units[-self.cfg.prewrite_recent_l1 :]):
            if pu.source_id not in seen_l0:
                seen_l0.add(pu.source_id)
                cand_l0.append(pu)
        if prior_units and len(bank.raw_vecs) == len(prior_units):
            sims = [(dot_product(v, raw_vec), u) for v, u in zip(bank.raw_vecs, prior_units)]
            sims.sort(key=lambda x: -x[0])
            for _, pu in sims[: self.cfg.prewrite_max_l1_candidates]:
                if pu.source_id not in seen_l0 and len(cand_l0) < self.cfg.prewrite_max_l1_candidates:
                    seen_l0.add(pu.source_id)
                    cand_l0.append(pu)

        # Archive immutable L0 unit immediately
        bank.add_raw_unit(raw)
        bank.raw_vecs.append(raw_vec)

        # Step 2: Structured extraction (LLM or deterministic override)
        user_prompt = self._build_writer_prompt(raw, speaker_name, related_atoms, cand_l0)
        if structured_override is not None:
            obj = structured_override
        else:
            out_txt, _ = self.generate_fn(
                user_prompt,
                system=ATOMIC_WRITER_PROMPT,
                temperature=0.0,
                max_tokens=1000,
                json_mode=self.json_mode,
            )
            bank.stats["writer_llm_calls"] = bank.stats.get("writer_llm_calls", 0) + 1
            obj = extract_json_object(out_txt)
            if not obj:
                out_txt, _ = self.generate_fn(
                    user_prompt + "\nReturn concise valid JSON only, no markdown.",
                    system=ATOMIC_WRITER_PROMPT,
                    temperature=0.0,
                    max_tokens=900,
                    json_mode=self.json_mode,
                )
                bank.stats["writer_llm_calls"] = bank.stats.get("writer_llm_calls", 0) + 1
                obj = extract_json_object(out_txt)
            if not obj:
                bank.unit_meta.setdefault(sid, {})["interaction_type"] = "general_qa"
                return {"action": "PARSE_FAIL", "source_id": sid}

        if self.cfg.log_writer_traces:
            bank.writer_traces.append({"source_id": sid, "prompt": user_prompt[:2000], "output": obj})

        itype = str(obj.get("interaction_type", "user_self_sharing")).strip().lower()
        if itype not in INTERACTION_TYPES:
            itype = "user_self_sharing"
        bank.unit_meta.setdefault(sid, {})["interaction_type"] = itype

        # Step 3: Parse atoms + SIM deterministic self-consistency guards
        raw_atoms = [a for a in (obj.get("atoms") or []) if isinstance(a, dict) and str(a.get("proposition", "")).strip()]
        if itype == "third_party_text_task" and len(raw_atoms) > 1:
            non_self = [a for a in raw_atoms if str(a.get("owner", "")).lower() in ("other_in_text", "companion")]
            if non_self:
                raw_atoms = non_self[:1]

        # Auto-withdrawal保底卡: guarantees withdrawal turns remain retrievable even if Writer leaves atoms empty
        if itype == "withdrawal_request" and not raw_atoms:
            first_line = raw.text.split("\n")[0].strip()
            raw_atoms = [
                {
                    "owner": "self",
                    "owner_name": speaker_name,
                    "rule_kind": "withdrawal",
                    "entity": "preference",
                    "slot": "withdrawal",
                    "value": "withdrawn",
                    "proposition": first_line[:240],
                    "scope": {},
                    "anchors": [],
                    "is_withdrawal": True,
                    "rationale": "User explicitly requested to forget/stop using a preference.",
                    "forbidden_scope": f"Do NOT apply withdrawn preference: {first_line[:180]}",
                    "triggers": [first_line[:100]],
                }
            ]

        created_atoms: list[AtomicFact] = []
        for a_dict in raw_atoms:
            owner = str(a_dict.get("owner", "self")).strip().lower()
            if owner in ("user", "me", "speaker", "primary_user"):
                owner = "self"
            elif owner in ("other", "third_party", "other_person", "someone_else"):
                owner = "other_in_text"
            elif owner not in OWNER_TYPES:
                owner = "self"
            owner_name = str(a_dict.get("owner_name", speaker_name or "user"))[:60]
            if owner == "other_in_text" and is_same_as_speaker(owner_name, speaker_name, speaker_aliases):
                owner = "self"
                if itype == "third_party_text_task":
                    itype = "user_editing_own_text"
                    bank.unit_meta[sid]["interaction_type"] = itype

            raw_rk = str(a_dict.get("rule_kind") or a_dict.get("kind") or "fact").strip().lower()
            if raw_rk in RULE_KINDS:
                rule_kind = raw_rk
            elif any(tok in raw_rk for tok in ("withdraw", "forget", "revoke", "retract")):
                rule_kind = "withdrawal"
            elif any(tok in raw_rk for tok in ("constraint", "reject", "hard", "health", "medical", "limit", "forbid", "boundary", "conflict", "crisis")):
                rule_kind = "hard_constraint"
            elif any(tok in raw_rk for tok in ("pref", "habit", "soft", "attitude", "style", "trait", "shift")):
                rule_kind = "soft_preference"
            elif any(tok in raw_rk for tok in ("goal", "need", "plan", "objective", "pressure", "task")):
                rule_kind = "goal"
            else:
                rule_kind = "fact"
            is_w = bool(a_dict.get("is_withdrawal", False)) or (itype == "withdrawal_request") or (rule_kind == "withdrawal")
            if is_w:
                rule_kind = "withdrawal"

            epistemic = str(a_dict.get("epistemic", "confirmed_long_term")).strip().lower()
            if epistemic not in EPISTEMIC_TYPES:
                epistemic = "confirmed_long_term"

            prop = str(a_dict.get("proposition", "")).strip()[:350]
            fscope = str(a_dict.get("forbidden_scope", "")).strip()[:220]
            if not fscope:
                if is_w:
                    fscope = f"Do NOT apply withdrawn preference: {prop[:150]}"
                elif owner in ("other_in_text", "companion"):
                    fscope = f"Belongs to {owner_name}, NOT the user ({prop[:130]})"

            raw_scope = a_dict.get("scope")
            if isinstance(raw_scope, dict):
                scope = {str(k): str(v) for k, v in raw_scope.items() if str(k).strip() and str(v).strip()}
            elif isinstance(raw_scope, str) and raw_scope.strip().lower() not in ("", "global", "all", "any", "general", "none"):
                scope = {"context": raw_scope.strip()[:80]}
            else:
                scope = {}
            anchors = [str(x).strip() for x in (a_dict.get("anchors") or []) if is_valid_anchor(str(x))]
            triggers = [str(t).strip()[:120] for t in (a_dict.get("triggers") or []) if str(t).strip()][:3]

            entity_val = str(a_dict.get("entity", "")).strip()[:80]
            slot_val = canonicalize_slot(str(a_dict.get("slot", "")).strip()[:80], entity=entity_val, proposition=prop)
            raw_prov = str(a_dict.get("scope_provenance", "")).strip()[:200]
            prov_verified = (not scope) or is_provenance_grounded(raw_prov, raw.text)
            atom = AtomicFact(
                atom_id=bank.next_atom_id(),
                source_id=sid,
                proposition=prop,
                owner=owner,
                owner_name=owner_name,
                interaction_type=itype,
                rule_kind=rule_kind,
                entity=entity_val,
                slot=slot_val,
                value=str(a_dict.get("value", "")).strip()[:120],
                scope=scope,
                scope_provenance=raw_prov if prov_verified else "",
                scope_provenance_verified=prov_verified,
                anchors=anchors,
                epistemic=epistemic,
                confidence=float(a_dict.get("confidence", 0.85)),
                is_withdrawal=is_w,
                rationale=str(a_dict.get("rationale", "")).strip()[:220],
                forbidden_scope=fscope,
                triggers=triggers,
                timestamp=raw.timestamp,
            )
            bank.add_atom(atom)
            created_atoms.append(atom)

        if created_atoms:
            avecs = self.embed_fn([a.search_text() for a in created_atoms])
            for atom, vec in zip(created_atoms, avecs):
                bank.atom_vecs[atom.atom_id] = vec

        # Step 4: Precision-first L0/L1 state edges (REVOKES / SUPERSEDES / NARROWS) + AND/OR maintenance
        maintenance_reports = self._apply_state_edges(
            bank,
            raw=raw,
            itype=itype,
            created_atoms=created_atoms,
            proposed_edges=obj.get("state_edges") or [],
            prior_sids=prior_sids,
            cand_l0=cand_l0,
            bypass_gate=(structured_override is not None and bool(obj.get("bypass_rerank_gate", False))),
        )

        # Step 5: Promote eligible self preference/constraint atoms to L2 ConditionalNodes + link ScopeEdges
        created_nodes: list[ConditionalNode] = []
        for atom in created_atoms:
            if atom.owner == "self" and not atom.is_withdrawal and atom.rule_kind in ("soft_preference", "hard_constraint", "goal"):
                explicit_override = any(
                    str(ed.get("relation", "")).upper() == "SUPERSEDES"
                    for ed in (obj.get("state_edges") or [])
                    if isinstance(ed, dict)
                )
                node = self._promote_atom_to_node(bank, atom, explicit_override=explicit_override)
                if node is not None:
                    created_nodes.append(node)

        # Step 6: Mode A — Bounded seed-fixed 1-2 hop pre-write bridging (<= K_r + K_r^2)
        # Share a single per-unit/per-session-window verification counter across ALL seeds!
        derived_nodes: list[ConditionalNode] = []
        if self.cfg.bridge_enabled:
            unit_verifies = shared_verify_counter if shared_verify_counter is not None else [0]
            for seed_atom in created_atoms:
                if seed_atom.is_withdrawal or seed_atom.owner != "self":
                    continue
                if unit_verifies[0] >= self.cfg.bridge_global_verify_cap:
                    break
                derived_nodes.extend(
                    self._bounded_bridge_from_seed(
                        bank,
                        seed_atom,
                        verifier_fn=bridge_verifier_fn,
                        unit_verify_counter=unit_verifies,
                    )
                )

        # Embed newly created upper nodes
        all_new_nodes = created_nodes + derived_nodes
        if all_new_nodes:
            nvecs = self.embed_fn([n.search_text() for n in all_new_nodes])
            for node, vec in zip(all_new_nodes, nvecs):
                bank.node_vecs[node.node_id] = vec

        return {
            "action": "INGESTED",
            "source_id": sid,
            "interaction_type": itype,
            "atoms_created": [a.atom_id for a in created_atoms],
            "nodes_created": [n.node_id for n in all_new_nodes],
            "derived_nodes": [n.node_id for n in derived_nodes],
            "maintenance_reports": maintenance_reports,
        }

    def _build_writer_prompt(
        self,
        raw: RawUnit,
        speaker_name: str,
        related_atoms: list[AtomicFact],
        cand_l0: list[RawUnit],
    ) -> str:
        atom_lines = (
            "\n".join(
                f"- {a.atom_id} [src={a.source_id} | owner={a.owner}({a.owner_name}) | slot={a.slot} | "
                f"scope={a.scope} | status={a.status}]: {a.proposition}"
                for a in related_atoms
            )
            or "(None yet)"
        )
        l0_lines = (
            "\n".join(f"- {u.source_id}: {u.text[:240]}" for u in cand_l0)
            or "(None)"
        )
        return (
            f"User Name: {speaker_name}\n"
            f"Existing Related Active Atoms:\n{atom_lines}\n\n"
            f"Recent / Related Prior L0 Units:\n{l0_lines}\n\n"
            f"Current Turn [{raw.source_id}] ({raw.timestamp}):\n{raw.text[:3500]}\n\n"
            f"Return valid JSON only."
        )

    def _apply_state_edges(
        self,
        bank: DUDHGBank,
        *,
        raw: RawUnit,
        itype: str,
        created_atoms: list[AtomicFact],
        proposed_edges: list[dict[str, Any]],
        prior_sids: set[str],
        cand_l0: list[RawUnit],
        bypass_gate: bool,
    ) -> list[MaintenanceReport]:
        reports: list[MaintenanceReport] = []
        sid = raw.source_id
        unit_has_withdrawal = (itype == "withdrawal_request") or any(a.is_withdrawal for a in created_atoms)
        q_line = raw.text.split("\n")[0][:500]
        w_scope = next((a.forbidden_scope for a in created_atoms if a.is_withdrawal), "")

        def _is_ambiguous(items: list[tuple[str, str, str]], ranked: list[tuple[int, float]], pos: int, sc: float) -> bool:
            return any(other != pos and items[other][0] == items[pos][0] and osc == sc for other, osc in ranked)

        accepted_any_revoke = False
        explicit_revoke_specified = False

        for ed in proposed_edges:
            if not isinstance(ed, dict):
                continue
            rel = str(ed.get("relation", "")).upper().strip()
            if rel not in ("REVOKES", "SUPERSEDES", "NARROWS"):
                continue
            if rel == "REVOKES" and not unit_has_withdrawal:
                continue
            if rel == "SUPERSEDES" and unit_has_withdrawal:
                continue

            tsid = str(ed.get("target_source_id") or "").strip()
            taid = str(ed.get("target_atom_id") or "").strip()
            tquote = str(ed.get("target_quote") or "").strip()
            reason = str(ed.get("reason", ""))[:200]

            if taid and taid in bank.atoms:
                tsid = bank.atoms[taid].source_id
            if tsid not in prior_sids:
                continue
            if rel == "REVOKES" and (taid or tquote):
                explicit_revoke_specified = True

            # Handle NARROWS (partial-domain narrowing, e.g. S18 narrows S14 intranet -> intranet + API P)
            if rel == "NARROWS" and taid and taid in bank.atoms:
                if bank.atoms[taid].status != "active":
                    continue
                new_val = str(ed.get("new_value", "")).strip() or bank.atoms[taid].value
                new_prop = str(ed.get("new_proposition", "")).strip() or bank.atoms[taid].proposition
                rep = narrow_atom_condition(
                    bank,
                    taid,
                    new_value=new_val,
                    new_proposition=new_prop,
                    by_source_id=sid,
                    reason=reason,
                )
                reports.append(rep)
                bank.add_state_edge(
                    StateEdge(
                        relation="SUPERSEDES",
                        from_source_id=sid,
                        target_source_id=tsid,
                        target_atom_id=taid,
                        reason=f"NARROWS: {reason}",
                        gate_score=9.9 if bypass_gate else 2.5,
                    )
                )
                continue

            # Resolve live target candidates within tsid (atomic-level or raw-span-level)
            cands: list[tuple[str, str, str]] = []
            prior_atom_ids = bank.atoms_by_source.get(tsid, [])
            for aid in prior_atom_ids:
                atom = bank.atoms[aid]
                if atom.status == "active" and not atom.is_withdrawal and (not taid or taid == aid):
                    cands.append((tsid, aid, atom.proposition))
            if not prior_atom_ids and not taid:
                retired = bank.unit_meta.get(tsid, {}).get("retired_spans", {})
                for sp in raw_fact_spans(bank.raw_by_id[tsid].text, bank.domain):
                    if sp not in retired and (not tquote or tquote in sp):
                        cands.append((tsid, "", sp))
            if not cands:
                continue

            if bypass_gate:
                chosen = [(cands[0], 5.0)]
            else:
                ranked = self.rerank_fn(q_line, [c[2] for c in cands], 512)
                threshold = self.cfg.revoke_gate_top1 if rel == "REVOKES" else self.cfg.supersede_gate
                chosen = []
                if ranked:
                    pos, sc = ranked[0]
                    if sc >= threshold and not _is_ambiguous(cands, ranked, pos, sc):
                        chosen.append((cands[pos], sc))

            for (c_tsid, c_aid, c_text), sc in chosen:
                new_status = "revoked" if rel == "REVOKES" else "superseded"
                if c_aid:
                    rep = retract_atom(bank, c_aid, by_source_id=sid, reason=reason, new_status=new_status)
                    reports.append(rep)
                else:
                    bank.unit_meta.setdefault(c_tsid, {}).setdefault("retired_spans", {})[c_text] = sid

                # Only mark entire L0 unit revoked/superseded if it had only 1 fact (anti-collateral rule!)
                all_aids = bank.atoms_by_source.get(c_tsid, [])
                whole_unit = (len(all_aids) == 1) if c_aid else (len(raw_fact_spans(bank.raw_by_id[c_tsid].text, bank.domain)) == 1)
                if whole_unit:
                    if rel == "REVOKES":
                        bank.revoked_units[c_tsid] = {
                            "revoked_by": sid,
                            "reason": reason,
                            "gate_score": round(sc, 3),
                            "forbidden_scope": w_scope,
                        }
                    else:
                        bank.superseded_units[c_tsid] = {
                            "superseded_by": sid,
                            "reason": reason,
                            "gate_score": round(sc, 3),
                        }

                bank.add_state_edge(
                    StateEdge(
                        relation=rel,
                        from_source_id=sid,
                        target_source_id=c_tsid,
                        target_atom_id=c_aid,
                        target_quote="" if c_aid else c_text,
                        reason=reason,
                        gate_score=round(sc, 3),
                    )
                )
                if rel == "REVOKES":
                    accepted_any_revoke = True

        # L0-anchored precision fallback for withdrawal turns (covers KEEP_RAW_ONLY prior turns!)
        if unit_has_withdrawal and not accepted_any_revoke and not explicit_revoke_specified:
            pool: list[tuple[str, str, str]] = []
            for pu in cand_l0:
                psid = pu.source_id
                if psid in bank.revoked_units:
                    continue
                paids = bank.atoms_by_source.get(psid, [])
                if paids:
                    for aid in paids:
                        a = bank.atoms[aid]
                        if a.status == "active" and not a.is_withdrawal:
                            pool.append((psid, aid, a.proposition))
                else:
                    retired = bank.unit_meta.get(psid, {}).get("retired_spans", {})
                    for sp in raw_fact_spans(pu.text, bank.domain):
                        if sp not in retired:
                            pool.append((psid, "", sp))
            if pool:
                ranked = self.rerank_fn(q_line, [c[2] for c in pool], 512)
                if ranked and ranked[0][1] >= self.cfg.revoke_fallback_gate:
                    pos, sc = ranked[0]
                    if not _is_ambiguous(pool, ranked, pos, sc):
                        c_tsid, c_aid, c_text = pool[pos]
                        if c_aid:
                            reports.append(retract_atom(bank, c_aid, by_source_id=sid, reason=w_scope, new_status="revoked"))
                        else:
                            bank.unit_meta.setdefault(c_tsid, {}).setdefault("retired_spans", {})[c_text] = sid
                        bank.add_state_edge(
                            StateEdge(
                                relation="REVOKES",
                                from_source_id=sid,
                                target_source_id=c_tsid,
                                target_atom_id=c_aid,
                                target_quote="" if c_aid else c_text,
                                reason=w_scope,
                                gate_score=round(sc, 3),
                                fallback=True,
                            )
                        )
        return reports

    def _promote_atom_to_node(
        self,
        bank: DUDHGBank,
        atom: AtomicFact,
        *,
        explicit_override: bool = False,
    ) -> ConditionalNode | None:
        candidate = ConditionalNode(
            node_id=bank.next_node_id(),
            proposition=atom.proposition,
            rule_kind=atom.rule_kind,
            owner=atom.owner,
            owner_name=atom.owner_name,
            entity=atom.entity,
            slot=atom.slot,
            value=atom.value,
            scope=dict(atom.scope),
            scope_provenance=atom.scope_provenance,
            scope_provenance_source_id=atom.source_id,
            scope_provenance_verified=atom.scope_provenance_verified,
            triggers=list(atom.triggers),
            rationale=atom.rationale,
            forbidden_scope=atom.forbidden_scope,
            support_bit=1,
            support_score=atom.confidence,
            derived=False,
            timestamp=atom.timestamp,
        )
        return self._register_node_with_scope_edges(
            bank,
            candidate,
            premise_atom_ids=[atom.atom_id],
            discovery_path_atoms=[atom.atom_id],
            confidence=atom.confidence,
            explicit_override=explicit_override,
        )

    def _register_node_with_scope_edges(
        self,
        bank: DUDHGBank,
        candidate: ConditionalNode,
        *,
        premise_atom_ids: list[str],
        discovery_path_atoms: list[str],
        confidence: float,
        required_atom_values: dict[str, str] | None = None,
        explicit_override: bool = False,
        rationale: str = "",
    ) -> ConditionalNode:
        """DU-DHG v4 Module 3 — Decoupled Coarse Recall + Semantic Scope Comparator.

        Step A: Recall candidate active same-owner peers via Dense Top-M union shared anchors
                (plus exact non-generic slot matches).
        Step B: Run `SemanticScopeComparator` (Comparable Dimension Gate -> `ORTHOGONAL` skip,
                else 5-way Scope Algebra with grounded provenance guard).
        """
        cand_vec = self.embed_fn([candidate.search_text()])[0]
        recalled_peers = recall_scope_candidates(
            bank,
            candidate,
            candidate_vec=cand_vec,
            top_m=self.cfg.scope_recall_top_m,
            min_sim=self.cfg.scope_recall_min_sim,
        )

        # DU-DHG v4.1: 1-to-M batched decomposed comparison (cuts LLM calls up to M-fold!)
        batch_verdicts, cmp_llm_calls = self.scope_comparator.compare_batch(
            recalled_peers, candidate, explicit_override=explicit_override
        )
        if cmp_llm_calls:
            bank.stats["comparator_llm_calls"] = bank.stats.get("comparator_llm_calls", 0) + cmp_llm_calls

        pair_verdicts: list[tuple[ConditionalNode, str, str, str, str]] = []
        for old_node, action, src_id, dst_id, comp_reason in batch_verdicts:
            bank.stats["scope_pairs_compared"] = bank.stats.get("scope_pairs_compared", 0) + 1
            if action == "ORTHOGONAL":
                bank.stats["scope_pairs_orthogonal"] = bank.stats.get("scope_pairs_orthogonal", 0) + 1
                continue
            if action == "MERGE_SUPPORT":
                hedge = SupportHyperedge(
                    edge_id=bank.next_hyperedge_id(),
                    target_node_id=old_node.node_id,
                    premise_atom_ids=list(premise_atom_ids),
                    discovery_path_atoms=list(discovery_path_atoms),
                    confidence=confidence,
                    rationale=rationale or candidate.rationale,
                    required_atom_values=dict(required_atom_values or {}),
                )
                bank.add_hyperedge(hedge)
                evaluate_hyperedge(bank, hedge)
                recompute_node(bank, old_node.node_id)
                return old_node
            pair_verdicts.append((old_node, action, src_id, dst_id, comp_reason))

        # Otherwise register as a new upper node + its version-locked AND support hyperedge
        bank.add_node(candidate)
        bank.node_vecs[candidate.node_id] = cand_vec
        hedge = SupportHyperedge(
            edge_id=bank.next_hyperedge_id(),
            target_node_id=candidate.node_id,
            premise_atom_ids=list(premise_atom_ids),
            discovery_path_atoms=list(discovery_path_atoms),
            confidence=confidence,
            rationale=rationale or candidate.rationale,
            required_atom_values=dict(required_atom_values or {}),
        )
        bank.add_hyperedge(hedge)
        evaluate_hyperedge(bank, hedge)
        recompute_node(bank, candidate.node_id)

        # Link verified 5-way scope edges against comparable recalled peers
        for old_node, action, src_id, dst_id, comp_reason in pair_verdicts:
            if action in ("KEEP_BOTH_UNKNOWN", "MERGE_SUPPORT", "ORTHOGONAL"):
                continue
            bank.add_scope_edge(
                ScopeEdge(
                    edge_id=bank.next_scope_edge_id(),
                    relation=action,
                    src_node_id=src_id,
                    dst_node_id=dst_id,
                    slot=candidate.slot or old_node.slot,
                    reason=comp_reason or f"{action} on slot '{candidate.slot}'",
                    provenance=candidate.scope_provenance or old_node.scope_provenance,
                )
            )
            if action == "REVISE_SAME_SCOPE" and dst_id == old_node.node_id:
                old_node.temporal_active = False

        return candidate

    def discover_bounded_candidates(self, bank: DUDHGBank, seed_atom: AtomicFact) -> list[tuple[list[AtomicFact], list[str]]]:
        """Fixed-seed 1-2 projection hop candidate discovery through canonical hubs `V_hub`.

        Complexity Guarantee:
          - 1-hop neighbors of seed a0 capped at `K_r`
          - 2-hop extensions capped at `K_r` per 1-hop intermediate -> at most `K_r + K_r^2`
            candidates handed to verification per seed!
        Returns list of `(partner_atoms, discovery_path_atom_ids)`.
        """
        kr = max(1, self.cfg.bridge_kr)
        seed_keys = [normalize_key(a) for a in seed_atom.anchors if is_valid_anchor(a)]
        if is_valid_anchor(seed_atom.entity):
            ek = normalize_key(seed_atom.entity)
            if ek not in seed_keys:
                seed_keys.append(ek)
        if not seed_keys:
            return []

        # 1-hop neighbors sharing at least one valid hub key (from different turns or same turn)
        hop1_atoms: list[AtomicFact] = []
        seen_hop1: set[str] = {seed_atom.atom_id}
        for key in seed_keys:
            for aid in reversed(bank.hub_to_atoms.get(key, [])):
                if aid in seen_hop1:
                    continue
                atom = bank.atoms.get(aid)
                if atom and atom.status == "active" and not atom.is_withdrawal and atom.owner == seed_atom.owner:
                    seen_hop1.add(aid)
                    hop1_atoms.append(atom)
                    if len(hop1_atoms) >= kr:
                        break
            if len(hop1_atoms) >= kr:
                break

        candidates: list[tuple[list[AtomicFact], list[str]]] = []
        for mid in hop1_atoms:
            candidates.append(([mid], [seed_atom.atom_id, mid.atom_id]))

        if self.cfg.bridge_max_hops >= 2:
            for mid in hop1_atoms:
                mid_keys = [normalize_key(a) for a in mid.anchors if is_valid_anchor(a)]
                if is_valid_anchor(mid.entity):
                    mek = normalize_key(mid.entity)
                    if mek not in mid_keys:
                        mid_keys.append(mek)
                hop2_added = 0
                seen_h2 = {seed_atom.atom_id, mid.atom_id}
                for key in mid_keys:
                    for aid in reversed(bank.hub_to_atoms.get(key, [])):
                        if aid in seen_h2:
                            continue
                        atom2 = bank.atoms.get(aid)
                        if atom2 and atom2.status == "active" and not atom2.is_withdrawal and atom2.owner == seed_atom.owner:
                            seen_h2.add(aid)
                            candidates.append(([mid, atom2], [seed_atom.atom_id, mid.atom_id, atom2.atom_id]))
                            hop2_added += 1
                            if hop2_added >= kr:
                                break
                    if hop2_added >= kr:
                        break

        # Hard cap: strictly <= K_r + K_r^2
        max_bound = kr + kr * kr
        return candidates[:max_bound]

    def _bounded_bridge_from_seed(
        self,
        bank: DUDHGBank,
        seed_atom: AtomicFact,
        *,
        verifier_fn: Callable[[AtomicFact, list[AtomicFact], list[str]], dict[str, Any] | None] | None = None,
        unit_verify_counter: list[int] | None = None,
    ) -> list[ConditionalNode]:
        candidates = self.discover_bounded_candidates(bank, seed_atom)
        bank.stats["bridge_candidates_generated"] += len(candidates)

        derived: list[ConditionalNode] = []
        counter = unit_verify_counter if unit_verify_counter is not None else [0]
        for partners, path_ids in candidates:
            if counter[0] >= self.cfg.bridge_global_verify_cap:
                break
            counter[0] += 1
            bank.stats["bridge_candidates_verified"] += 1

            if verifier_fn is not None:
                verdict = verifier_fn(seed_atom, partners, path_ids)
            else:
                verdict = self._llm_verify_bridge(seed_atom, partners, path_ids)

            if not verdict or not verdict.get("entailed"):
                continue
            conf = float(verdict.get("confidence", 0.8))
            if conf < self.cfg.bridge_min_support_conf:
                continue

            # Fail-closed premise validation: if the verifier cites ANY unseen, nonexistent, or inactive
            # atom ID in `logical_premise_ids`, REJECT the entire derived conclusion instead of silently
            # pruning the illegal ID and registering an unverified subset!
            allowed_ids = {seed_atom.atom_id} | {p.atom_id for p in partners}
            raw_pids = [str(pid).strip() for pid in (verdict.get("logical_premise_ids") or path_ids) if str(pid).strip()]
            if any((pid not in allowed_ids) or (pid not in bank.atoms) or (bank.atoms[pid].status != "active") for pid in raw_pids):
                bank.stats["bridge_rejected_invalid_premises"] = bank.stats.get("bridge_rejected_invalid_premises", 0) + 1
                continue
            premise_ids = list(dict.fromkeys(raw_pids))
            if len(premise_ids) < 2:
                continue

            d_entity = str(verdict.get("entity", seed_atom.entity)).strip()[:80]
            d_prop = str(verdict.get("proposition", "")).strip()[:350]
            d_slot = canonicalize_slot(
                str(verdict.get("slot", seed_atom.slot or "derived_constraint")).strip()[:80],
                entity=d_entity,
                proposition=d_prop,
            )
            d_scope = dict(verdict.get("scope") or seed_atom.scope)
            d_prov = str(verdict.get("scope_provenance", seed_atom.scope_provenance)).strip()[:200]
            prem_raw_corpus = "\n".join(
                bank.raw_by_id[bank.atoms[pid].source_id].text
                for pid in premise_ids
                if bank.atoms[pid].source_id in bank.raw_by_id
            )
            d_prov_verified = (not d_scope) or is_provenance_grounded(d_prov, prem_raw_corpus)
            node = ConditionalNode(
                node_id=bank.next_node_id(),
                proposition=d_prop,
                rule_kind=str(verdict.get("rule_kind", "hard_constraint")),
                owner=seed_atom.owner,
                owner_name=seed_atom.owner_name,
                entity=d_entity,
                slot=d_slot,
                value=str(verdict.get("value", "")).strip()[:120],
                scope=d_scope,
                scope_provenance=d_prov if d_prov_verified else "",
                scope_provenance_source_id=seed_atom.source_id,
                scope_provenance_verified=d_prov_verified,
                triggers=[str(t).strip()[:120] for t in (verdict.get("triggers") or []) if str(t).strip()][:3],
                rationale=str(verdict.get("rationale", ""))[:220],
                support_bit=1,
                support_score=conf,
                derived=True,
                timestamp=seed_atom.timestamp,
            )
            registered = self._register_node_with_scope_edges(
                bank,
                node,
                premise_atom_ids=premise_ids,
                discovery_path_atoms=list(path_ids),
                confidence=conf,
                required_atom_values=verdict.get("required_atom_values") or {},
                rationale=node.rationale,
            )
            derived.append(registered)
        return derived

    def _llm_verify_bridge(
        self,
        seed_atom: AtomicFact,
        partners: list[AtomicFact],
        path_ids: list[str],
    ) -> dict[str, Any] | None:
        all_atoms = [seed_atom] + partners
        lines = [
            f"- {a.atom_id} [src={a.source_id} | slot={a.slot} | value={a.value} | scope={a.scope}]: {a.proposition}"
            for a in all_atoms
        ]
        prompt = (
            f"Discovery Path: {' -> '.join(path_ids)}\n"
            f"Candidate Premise Atoms:\n" + "\n".join(lines) + "\n\n"
            f"Determine whether their conjunction entails a concrete implicit constraint or preference."
        )
        try:
            out_txt, _ = self.generate_fn(
                prompt,
                system=BRIDGE_VERIFIER_PROMPT,
                temperature=0.0,
                max_tokens=500,
                json_mode=self.json_mode,
            )
        except RuntimeError as exc:
            if "blocked by our safety systems" in str(exc):
                print(f"  [warn] safety-filtered bridge candidate skipped ({seed_atom.atom_id})", flush=True)
                return None
            raise
        return extract_json_object(out_txt)
