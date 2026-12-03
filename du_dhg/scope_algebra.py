"""Five-Way Scope Algebra, Three-State ScopeMatch, and Conflict-First Adjudicator.

Implements the formal comparison-domain and applicability semantics:
  1. Same-slot comparison determines rule override vs. conflict; cross-slot rules
     are evaluated independently (joint feasibility checked separately).
  2. Five scope set relations over structured attribute-value conditions:
       - DISJOINT: provably empty intersection (requires provenance-backed differing
         value on a mutually exclusive dimension) -> COEXIST_DISJOINT
       - SUBSUME: strict directional inclusion (general parent superset of specific child)
         -> SUBSUME_EXCEPTION (overrides only conflicting slot, inherits unrelated slots)
       - OVERLAP: non-empty intersection, neither contains the other -> OVERLAP_COEXIST
         (or partial-domain override / conflict)
       - EQUAL: identical applicability scope -> same value merges as OR alternative support;
         different value revises ONLY with explicit override signal, else CONFLICT
       - UNKNOWN: missing distinguishing evidence -> keep both & clarify when query affected
  3. Three-state query-time ScopeMatch: MATCH | MISMATCH | UNDERSPECIFIED.
  4. Conflict-first adjudication order:
       Exclude MISMATCH -> apply explicit override & certified SUBSUME exceptions ->
       retain unresolved same-slot CONFLICT for clarification (takes precedence over MATCH!) ->
       output remaining MATCH (hard constraints before soft preferences, ranked by c(v))
       and UNDERSPECIFIED conditional branches.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .schema import ConditionalNode, is_comparison_slot, normalize_key

# Dimensions where two distinct canonical values are mutually exclusive by definition
# (unless the query explicitly declares a hybrid/mixed compound condition like "business+family").
EXCLUSIVE_SCOPE_DIMS = {
    "trip_type",
    "travel_mode",
    "meeting_type",
    "audience",
    "environment",
    "network_zone",
    "region",
    "diet_mode",
    "meal_context",
    "event",
    "occasion",
}

ScopeMatcherFn = Callable[[ConditionalNode, dict[str, str], str], str]
ScopeCompareFn = Callable[[ConditionalNode, ConditionalNode], dict[str, Any]]
ScopeBatchCompareFn = Callable[[list[ConditionalNode], ConditionalNode], Any]


def recall_scope_candidates(
    bank: Any,
    candidate: ConditionalNode,
    candidate_vec: list[float] | None = None,
    *,
    top_m: int = 5,
    min_sim: float = 0.15,
) -> list[ConditionalNode]:
    """DU-DHG v4 Step A — Coarse Semantic/Anchor Recall (replaces rigid slot-only lookup!).

    Among active same-owner L2 nodes, unions:
      1. Dense vector similarity Top-M (`top_m`, when embeddings are available),
      2. Shared valid projection anchors (`anchors` / `entity`),
      3. Exact normalized non-generic `slot` matches (for structured task specs).
    """
    from .llm_clients import dot_product
    from .schema import canonical_owner_group, is_valid_anchor

    cand_owner = canonical_owner_group(candidate.owner)
    active_peers = [
        n
        for n in bank.nodes.values()
        if n.node_id != candidate.node_id
        and n.support_bit == 1
        and n.temporal_active
        and canonical_owner_group(n.owner) == cand_owner
    ]
    if not active_peers:
        return []

    recalled_ids: list[str] = []
    seen: set[str] = set()

    def _add(nid: str) -> None:
        if nid not in seen:
            seen.add(nid)
            recalled_ids.append(nid)

    # 1. Exact non-generic slot match
    if is_comparison_slot(candidate.slot):
        cslot = normalize_key(candidate.slot)
        for n in active_peers:
            if is_comparison_slot(n.slot) and normalize_key(n.slot) == cslot:
                _add(n.node_id)

    # 2. Shared canonical anchor / entity match
    cand_keys: set[str] = set()
    if is_valid_anchor(candidate.entity):
        cand_keys.add(normalize_key(candidate.entity))
    for t in candidate.triggers:
        if is_valid_anchor(t):
            cand_keys.add(normalize_key(t))
    if cand_keys:
        for n in active_peers:
            n_keys: set[str] = set()
            if is_valid_anchor(n.entity):
                n_keys.add(normalize_key(n.entity))
            for t in n.triggers:
                if is_valid_anchor(t):
                    n_keys.add(normalize_key(t))
            if cand_keys & n_keys:
                _add(n.node_id)

    # 3. Dense vector Top-M recall (catches open-domain paraphrases & cross-lingual synonyms!)
    if candidate_vec and top_m > 0:
        scored: list[tuple[float, str]] = []
        for n in active_peers:
            nvec = bank.node_vecs.get(n.node_id)
            if nvec:
                sim = dot_product(candidate_vec, nvec)
                if sim > min_sim:
                    scored.append((sim, n.node_id))
        scored.sort(key=lambda x: -x[0])
        for _, nid in scored[:top_m]:
            _add(nid)

    by_id = {n.node_id: n for n in active_peers}
    return [by_id[nid] for nid in recalled_ids if nid in by_id]


def map_decomposed_verdict_to_action(
    node_old: ConditionalNode,
    node_new: ConditionalNode,
    verdict: dict[str, Any],
    *,
    explicit_override: bool = False,
) -> tuple[str, str, str, str]:
    """DU-DHG v4.1 Deterministic Scope Algebra over 3 decomposed LLM predicates.

    Takes the atomic LLM predictions (`same_decision_dimension`, `scope_relation`,
    `value_relation`, optional `explicit_override`) and deterministically computes the
    exact `ScopeEdge` action while enforcing grounded provenance guards.
    """
    if not verdict or not bool(verdict.get("same_decision_dimension", False)):
        return "ORTHOGONAL", "", "", str((verdict or {}).get("reason", "Orthogonal decision dimensions"))[:200]

    scope_rel = str(verdict.get("scope_relation", "UNKNOWN")).upper().strip()
    val_rel = str(verdict.get("value_relation", "COMPATIBLE")).upper().strip()
    llm_override = bool(verdict.get("explicit_override", False))
    eff_override = bool(explicit_override or llm_override)
    reason = str(verdict.get("reason", f"{scope_rel}/{val_rel} via batched decomposed comparator"))[:200]

    has_prov_old = bool((node_old.scope_provenance and node_old.scope_provenance_verified) or not node_old.scope)
    has_prov_new = bool((node_new.scope_provenance and node_new.scope_provenance_verified) or not node_new.scope)

    if scope_rel == "DISJOINT":
        if has_prov_old and has_prov_new and (node_old.scope or node_new.scope):
            return "COEXIST_DISJOINT", node_old.node_id, node_new.node_id, reason
        return "KEEP_BOTH_UNKNOWN", node_old.node_id, node_new.node_id, "Unverified scope provenance for DISJOINT"

    if scope_rel in ("OLD_SUBSUMES_NEW", "NEW_SUBSUMES_OLD"):
        if val_rel in ("EQUIVALENT", "COMPATIBLE"):
            return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id, reason
        if scope_rel == "NEW_SUBSUMES_OLD":
            parent, child = node_new, node_old
        else:
            parent, child = node_old, node_new
        if child.scope_provenance and child.scope_provenance_verified:
            return "SUBSUME_EXCEPTION", parent.node_id, child.node_id, reason
        return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id, "Unverified child provenance for SUBSUME"

    if scope_rel == "EQUAL":
        if val_rel == "EQUIVALENT":
            return "MERGE_SUPPORT", node_old.node_id, node_new.node_id, reason
        if val_rel == "COMPATIBLE":
            return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id, reason
        if eff_override:
            return "REVISE_SAME_SCOPE", node_new.node_id, node_old.node_id, reason
        return "CONFLICT", node_old.node_id, node_new.node_id, reason

    if scope_rel == "OVERLAP":
        if val_rel in ("EQUIVALENT", "COMPATIBLE"):
            return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id, reason
        if eff_override:
            return "REVISE_SAME_SCOPE", node_new.node_id, node_old.node_id, reason
        return "CONFLICT", node_old.node_id, node_new.node_id, reason

    return "KEEP_BOTH_UNKNOWN", node_old.node_id, node_new.node_id, reason


class SemanticScopeComparator:
    """DU-DHG v4.1 Step B — 1-to-M Batched Decomposed Comparator (`ORTHOGONAL` Gate) + 5-Way Scope Algebra.

    Eliminates brittle hardcoded slot synonym dictionaries while preventing O(R * M) LLM call blowup:
      - In batched mode (`use_batch=True`, default), sends ONE 1-to-M call per new node asking
        for sparse comparable peers with 3 atomic predicates (`same_decision_dimension`,
        `scope_relation`, `value_relation`), then applies deterministic Python Scope Algebra
        (`map_decomposed_verdict_to_action`) with strict grounded provenance guards!
      - Preserves full backward compatibility with pairwise `compare()` / `compare_fn` and
        zero-LLM offline deterministic fallback.
    """

    def __init__(
        self,
        *,
        generate_fn: Any = None,
        compare_fn: ScopeCompareFn | None = None,
        batch_compare_fn: ScopeBatchCompareFn | None = None,
        json_mode: bool = True,
        batch_size: int = 8,
        use_batch: bool = True,
    ):
        self.generate_fn = generate_fn
        self.compare_fn = compare_fn
        self.batch_compare_fn = batch_compare_fn
        self.json_mode = json_mode
        self.batch_size = max(1, int(batch_size))
        self.use_batch = bool(use_batch)

    def compare_batch(
        self,
        old_nodes: list[ConditionalNode],
        node_new: ConditionalNode,
        *,
        explicit_override: bool = False,
    ) -> tuple[list[tuple[ConditionalNode, str, str, str, str]], int]:
        """Compare `node_new` against `old_nodes` in 1-to-M batches.

        Returns `(verdicts, llm_calls_made)` where each verdict is
        `(old_node, action, src_id, dst_id, reason)`.
        """
        if not old_nodes:
            return [], 0

        # Priority 1: explicit pairwise mock hook (backward compatibility with v4.0 tests)
        if self.compare_fn is not None:
            out: list[tuple[ConditionalNode, str, str, str, str]] = []
            for old_n in old_nodes:
                action, src_id, dst_id, reason = self.compare(old_n, node_new, explicit_override=explicit_override)
                out.append((old_n, action, src_id, dst_id, reason))
            return out, 0

        # Priority 2: 1-to-M batched decomposed comparison (1 LLM call per <= batch_size peers!)
        if self.batch_compare_fn is not None or (self.generate_fn is not None and self.use_batch):
            results: list[tuple[ConditionalNode, str, str, str, str]] = []
            llm_calls = 0
            for start in range(0, len(old_nodes), self.batch_size):
                chunk = old_nodes[start : start + self.batch_size]
                raw_items = self._invoke_batch_comparator(chunk, node_new)
                if self.batch_compare_fn is None:
                    llm_calls += 1
                by_pid: dict[str, dict[str, Any]] = {}
                for item in raw_items:
                    if isinstance(item, dict):
                        pid = str(item.get("peer_id") or "").strip()
                        if pid:
                            by_pid[pid] = item
                for old_n in chunk:
                    item = by_pid.get(old_n.node_id)
                    if item is None:
                        results.append((old_n, "ORTHOGONAL", "", "", "Omitted as orthogonal by 1-to-M comparator"))
                    else:
                        action, src_id, dst_id, reason = map_decomposed_verdict_to_action(
                            old_n, node_new, item, explicit_override=explicit_override
                        )
                        results.append((old_n, action, src_id, dst_id, reason))
            return results, llm_calls

        # Priority 3: pairwise live LLM comparator (explicitly opted out of batching)
        if self.generate_fn is not None:
            out = []
            for old_n in old_nodes:
                action, src_id, dst_id, reason = self.compare(old_n, node_new, explicit_override=explicit_override)
                out.append((old_n, action, src_id, dst_id, reason))
            return out, len(old_nodes)

        # Priority 4: zero-LLM deterministic structural fallback
        out = []
        for old_n in old_nodes:
            action, src_id, dst_id, reason = self.compare(old_n, node_new, explicit_override=explicit_override)
            out.append((old_n, action, src_id, dst_id, reason))
        return out, 0

    def _invoke_batch_comparator(
        self,
        chunk: list[ConditionalNode],
        node_new: ConditionalNode,
    ) -> list[dict[str, Any]]:
        if self.batch_compare_fn is not None:
            res = self.batch_compare_fn(chunk, node_new)
            if isinstance(res, dict):
                return [x for x in (res.get("comparisons") or []) if isinstance(x, dict)]
            return [x for x in (res or []) if isinstance(x, dict)]

        from .llm_clients import extract_json_object
        from .prompts import SEMANTIC_SCOPE_BATCH_COMPARATOR_PROMPT

        peer_lines = [
            f"- {n.node_id}: Proposition={n.proposition!r} | Entity/Slot/Value=({n.entity} | {n.slot} | {n.value}) | "
            f"Scope={n.scope} (provenance={n.scope_provenance!r})"
            for n in chunk
        ]
        prompt = (
            f"NEW_RULE ({node_new.node_id}):\n"
            f"  Proposition: {node_new.proposition!r}\n"
            f"  Entity/Slot/Value: ({node_new.entity} | {node_new.slot} | {node_new.value})\n"
            f"  Scope: {node_new.scope} (provenance={node_new.scope_provenance!r})\n\n"
            f"EXISTING_RULES ({len(chunk)} candidates, same owner):\n"
            + "\n".join(peer_lines)
            + "\n\nOutput valid JSON only with key `comparisons` (omit orthogonal rules)."
        )
        try:
            out_txt, _ = self.generate_fn(
                prompt,
                system=SEMANTIC_SCOPE_BATCH_COMPARATOR_PROMPT,
                temperature=0.0,
                max_tokens=700,
                json_mode=self.json_mode,
            )
        except RuntimeError as exc:
            if "blocked by our safety systems" in str(exc):
                print(f"  [warn] safety-filtered scope batch skipped ({node_new.node_id})", flush=True)
                return []
            raise
        obj = extract_json_object(out_txt)
        if not obj:
            return []
        return [x for x in (obj.get("comparisons") or []) if isinstance(x, dict)]

    def compare(
        self,
        node_old: ConditionalNode,
        node_new: ConditionalNode,
        *,
        explicit_override: bool = False,
    ) -> tuple[str, str, str, str]:
        """Return `(action, src_id, dst_id, reason)` where `action` may be `"ORTHOGONAL"`."""
        if self.compare_fn is not None or self.generate_fn is not None:
            verdict = self._invoke_semantic_comparator(node_old, node_new)
            if verdict is not None:
                if "same_decision_dimension" in verdict:
                    return map_decomposed_verdict_to_action(
                        node_old, node_new, verdict, explicit_override=explicit_override
                    )
                if not verdict.get("comparable", False) or str(verdict.get("relation", "")).upper() == "ORTHOGONAL":
                    return "ORTHOGONAL", "", "", str(verdict.get("reason", "Orthogonal dimensions"))
                rel = str(verdict.get("relation", "UNKNOWN")).upper().strip()
                direction = str(verdict.get("direction", "symmetric")).lower().strip()
                reason = str(verdict.get("reason", f"{rel} via semantic comparator"))[:200]

                # Enforce grounded provenance guard even on semantic LLM verdicts!
                has_prov_old = bool((node_old.scope_provenance and node_old.scope_provenance_verified) or not node_old.scope)
                has_prov_new = bool((node_new.scope_provenance and node_new.scope_provenance_verified) or not node_new.scope)

                if rel == "MERGE_SUPPORT":
                    return "MERGE_SUPPORT", node_old.node_id, node_new.node_id, reason
                if rel == "COEXIST_DISJOINT":
                    if has_prov_old and has_prov_new and (node_old.scope or node_new.scope):
                        return "COEXIST_DISJOINT", node_old.node_id, node_new.node_id, reason
                    return "KEEP_BOTH_UNKNOWN", node_old.node_id, node_new.node_id, "Unverified scope provenance for DISJOINT"
                if rel == "SUBSUME_EXCEPTION":
                    if direction == "new_subsumes_old":
                        child, parent = node_old, node_new
                    else:
                        child, parent = node_new, node_old
                    if child.scope_provenance and child.scope_provenance_verified:
                        return "SUBSUME_EXCEPTION", parent.node_id, child.node_id, reason
                    return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id, "Unverified child provenance for SUBSUME"
                if rel == "REVISE_SAME_SCOPE":
                    return "REVISE_SAME_SCOPE", node_new.node_id, node_old.node_id, reason
                if rel == "CONFLICT":
                    if explicit_override:
                        return "REVISE_SAME_SCOPE", node_new.node_id, node_old.node_id, reason
                    return "CONFLICT", node_old.node_id, node_new.node_id, reason
                if rel == "OVERLAP_COEXIST":
                    return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id, reason
                return "KEEP_BOTH_UNKNOWN", node_old.node_id, node_new.node_id, reason

        # Deterministic zero-LLM structural fallback (only compares matching non-generic slots)
        if not (is_comparison_slot(node_old.slot) and is_comparison_slot(node_new.slot)):
            return "ORTHOGONAL", "", "", "Missing comparable attribute slot"
        if normalize_key(node_old.slot) != normalize_key(node_new.slot):
            return "ORTHOGONAL", "", "", "Distinct attribute slots"
        action, src_id, dst_id = decide_node_pair_relation(
            node_new, node_old, explicit_override=explicit_override
        )
        return action, src_id, dst_id, f"{action} on slot '{node_new.slot}'"

    def _invoke_semantic_comparator(self, node_old: ConditionalNode, node_new: ConditionalNode) -> dict[str, Any] | None:
        if self.compare_fn is not None:
            return self.compare_fn(node_old, node_new)
        from .llm_clients import extract_json_object
        from .prompts import SEMANTIC_SCOPE_COMPARATOR_PROMPT

        prompt = (
            f"Rule A (older, {node_old.node_id}):\n"
            f"  Proposition: {node_old.proposition}\n"
            f"  Entity/Slot/Value: {node_old.entity} | {node_old.slot} | {node_old.value}\n"
            f"  Scope: {node_old.scope} (provenance: {node_old.scope_provenance!r})\n\n"
            f"Rule B (newer, {node_new.node_id}):\n"
            f"  Proposition: {node_new.proposition}\n"
            f"  Entity/Slot/Value: {node_new.entity} | {node_new.slot} | {node_new.value}\n"
            f"  Scope: {node_new.scope} (provenance: {node_new.scope_provenance!r})\n\n"
            f"Output valid JSON only."
        )
        out_txt, _ = self.generate_fn(
            prompt,
            system=SEMANTIC_SCOPE_COMPARATOR_PROMPT,
            temperature=0.0,
            max_tokens=300,
            json_mode=self.json_mode,
        )
        return extract_json_object(out_txt)


def _norm_scope(scope: dict[str, str] | None) -> dict[str, str]:
    if not scope:
        return {}
    out: dict[str, str] = {}
    for k, v in scope.items():
        nk = normalize_key(k)
        nv = normalize_key(v)
        if nk and nv and nv not in {"any", "*", "all", "global", "default"}:
            out[nk] = nv
    return out


def _split_compound_values(val: str) -> set[str]:
    """Support compound/mixed query conditions like 'business+family' or 'business,family'."""
    parts = [p.strip() for p in val.replace("+", ",").replace("/", ",").replace("&", ",").split(",")]
    return {p for p in parts if p}


def classify_scope_relation(
    scope_a: dict[str, str] | None,
    scope_b: dict[str, str] | None,
    *,
    exclusive_dims: set[str] | None = None,
    has_provenance_a: bool = True,
    has_provenance_b: bool = True,
) -> tuple[str, str]:
    """Classify the set relation between two applicability scopes `scope_a` and `scope_b`.

    Returns `(relation, direction)` where:
      - relation in {"EQUAL", "SUBSUME", "DISJOINT", "OVERLAP", "UNKNOWN"}
      - direction: "a_subsumes_b" | "b_subsumes_a" | "symmetric"
    Anti-spurious-differentiation guard: if a scope lacks verbatim provenance, avoid
    fabricating DISJOINT and fall back to UNKNOWN.
    """
    a = _norm_scope(scope_a)
    b = _norm_scope(scope_b)
    excl = exclusive_dims if exclusive_dims is not None else EXCLUSIVE_SCOPE_DIMS

    if a == b:
        return "EQUAL", "symmetric"

    shared_keys = set(a.keys()) & set(b.keys())
    for k in shared_keys:
        va = _split_compound_values(a[k])
        vb = _split_compound_values(b[k])
        if va.isdisjoint(vb):
            if k in excl and has_provenance_a and has_provenance_b:
                return "DISJOINT", "symmetric"
            return "UNKNOWN", "symmetric"

    # Check strict directional inclusion: fewer constraints = strictly larger applicability set!
    # A subsumes B iff every constraint of A is satisfied by B, and B adds stricter constraints.
    a_subset_of_b_keys = all(k in b and _split_compound_values(b[k]).issubset(_split_compound_values(a[k])) for k in a)
    b_subset_of_a_keys = all(k in a and _split_compound_values(a[k]).issubset(_split_compound_values(b[k])) for k in b)

    if a_subset_of_b_keys and not b_subset_of_a_keys:
        return "SUBSUME", "a_subsumes_b"
    if b_subset_of_a_keys and not a_subset_of_b_keys:
        return "SUBSUME", "b_subsumes_a"

    # Disjoint constraint dimensions (e.g., {region: overseas} vs {service: payment}):
    # intersection is non-empty ({region: overseas, service: payment}) -> OVERLAP.
    if not shared_keys and a and b:
        return "OVERLAP", "symmetric"

    # Shared keys agree or intersect, and each side adds orthogonal dimensions -> OVERLAP.
    if shared_keys:
        return "OVERLAP", "symmetric"

    return "UNKNOWN", "symmetric"


_GENERIC_ENTITIES = {"", "user", "self", "general", "preference", "system", "constraint", "task", "item"}


def _entities_compatible(ent_a: str, ent_b: str) -> bool:
    """Two nodes only compete on the same slot if they target compatible entities."""
    na = normalize_key(ent_a)
    nb = normalize_key(ent_b)
    if na in _GENERIC_ENTITIES or nb in _GENERIC_ENTITIES:
        return True
    return na == nb or (na in nb) or (nb in na)


def decide_node_pair_relation(
    node_new: ConditionalNode,
    node_old: ConditionalNode,
    *,
    explicit_override: bool = False,
    same_value: bool | None = None,
) -> tuple[str, str, str]:
    """Map two same-slot nodes into a concrete `E_rel` edge action.

    Returns `(edge_relation, src_id, dst_id)` or `("MERGE_SUPPORT", existing_id, "")`
    or `("KEEP_BOTH_UNKNOWN", "", "")`.
    """
    if normalize_key(node_new.slot) != normalize_key(node_old.slot):
        # Cross-slot rules coexist independently; joint feasibility is evaluated at read time.
        return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id

    if not _entities_compatible(node_new.entity, node_old.entity):
        # Same slot applied to two distinct concrete entities (e.g. api_p vs api_q) does not conflict!
        return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id

    has_comparable_values = bool(normalize_key(node_new.value) and normalize_key(node_old.value))
    if same_value is None:
        same_value = bool(
            has_comparable_values
            and normalize_key(node_new.value) == normalize_key(node_old.value)
        )

    rel, direction = classify_scope_relation(
        node_old.scope,
        node_new.scope,
        has_provenance_a=bool((node_old.scope_provenance and node_old.scope_provenance_verified) or not node_old.scope),
        has_provenance_b=bool((node_new.scope_provenance and node_new.scope_provenance_verified) or not node_new.scope),
    )

    if rel == "DISJOINT":
        return "COEXIST_DISJOINT", node_old.node_id, node_new.node_id

    if rel == "UNKNOWN":
        return "KEEP_BOTH_UNKNOWN", node_old.node_id, node_new.node_id

    if rel == "SUBSUME":
        if same_value or not has_comparable_values:
            return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id
        # Anti-spurious-exception guard: narrower child scope MUST have grounded verbatim provenance!
        child_node = node_new if direction == "a_subsumes_b" else node_old
        if not (child_node.scope_provenance and child_node.scope_provenance_verified):
            return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id
        if direction == "a_subsumes_b":
            # old is parent general rule, new is specific exception
            return "SUBSUME_EXCEPTION", node_old.node_id, node_new.node_id
        # new is general rule, old is already a specific exception
        return "SUBSUME_EXCEPTION", node_new.node_id, node_old.node_id

    if rel == "OVERLAP":
        if same_value or not has_comparable_values:
            return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id
        if explicit_override:
            return "REVISE_SAME_SCOPE", node_new.node_id, node_old.node_id
        return "CONFLICT", node_old.node_id, node_new.node_id

    # rel == "EQUAL"
    if same_value:
        return "MERGE_SUPPORT", node_old.node_id, node_new.node_id
    if not has_comparable_values:
        # Unstructured notes lacking comparable opposing values coexist instead of false-conflicting
        return "OVERLAP_COEXIST", node_old.node_id, node_new.node_id
    if explicit_override:
        return "REVISE_SAME_SCOPE", node_new.node_id, node_old.node_id
    return "CONFLICT", node_old.node_id, node_new.node_id


def rule_based_scope_match(node: ConditionalNode, query_scope: dict[str, str], query_text: str = "") -> str:
    """Deterministic 3-state ScopeMatch in {MATCH, MISMATCH, UNDERSPECIFIED}.

    - If node has empty/global scope -> MATCH.
    - For each required (dim, val) in node.scope:
      * If query_scope provides dim:
          - If compound query values intersect node's values -> satisfied for this dim
          - Else if dim is exclusive -> MISMATCH
          - Else -> UNDERSPECIFIED
      * Else (query does not bind dim):
          - Mark UNDERSPECIFIED (never silently pretend it matched!).
    """
    n_scope = _norm_scope(node.scope)
    if not n_scope:
        return "MATCH"

    q_scope = _norm_scope(query_scope)
    q_lower = normalize_key(query_text)

    has_underspecified = False
    for dim, n_val in n_scope.items():
        n_vals = _split_compound_values(n_val)
        if dim in q_scope:
            q_vals = _split_compound_values(q_scope[dim])
            if not n_vals.isdisjoint(q_vals):
                continue
            return "MISMATCH"
        # Soft check: did the literal query text explicitly name this scope value?
        if any(len(v) >= 2 and v in q_lower for v in n_vals):
            continue
        # Only exclusive / scenario-gating dimensions trigger UNDERSPECIFIED when unbound;
        # loose topical labels (e.g., domain/context/category) do not suppress active facts.
        if dim in EXCLUSIVE_SCOPE_DIMS:
            has_underspecified = True

    return "UNDERSPECIFIED" if has_underspecified else "MATCH"


@dataclass
class AdjudicationResult:
    """Structured output of read-time conflict-first adjudication."""
    active_hard: list[ConditionalNode] = field(default_factory=list)
    active_soft: list[ConditionalNode] = field(default_factory=list)
    clarify_conflicts: list[tuple[ConditionalNode, ConditionalNode, str]] = field(default_factory=list)
    conditional_branches: list[ConditionalNode] = field(default_factory=list)
    suppressed_by_exception: list[tuple[str, str]] = field(default_factory=list)  # (parent_id, child_id)
    excluded_mismatch: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_reasons: list[str] = field(default_factory=list)


class ScopeAdjudicator:
    """Conflict-first read-time adjudicator with pluggable ScopeMatcher hook.

    Training-Free default: `rule_based_scope_match` (or single-step constrained LLM classifier).
    Training-Based Hook 2: pass a fine-tuned lightweight `scope_matcher_fn` (0.5B-1.5B)
    without changing any upstream or downstream logic!
    """

    def __init__(self, scope_matcher_fn: ScopeMatcherFn | None = None):
        self.scope_matcher_fn = scope_matcher_fn or rule_based_scope_match

    def adjudicate(
        self,
        candidates: list[ConditionalNode],
        *,
        query_scope: dict[str, str],
        query_text: str = "",
        scope_edges: list[Any] | None = None,
        explicit_temp_override_slots: set[str] | None = None,
    ) -> AdjudicationResult:
        result = AdjudicationResult()
        override_slots = {normalize_key(s) for s in (explicit_temp_override_slots or set())}

        # Only consider currently supported & temporally active nodes
        live = [n for n in candidates if n.support_bit == 1 and n.temporal_active]
        by_id = {n.node_id: n for n in live}

        # Step 1: Evaluate 3-state ScopeMatch for every live candidate
        match_state: dict[str, str] = {}
        matched_ids: set[str] = set()
        underspec_ids: set[str] = set()
        for node in live:
            state = self.scope_matcher_fn(node, query_scope, query_text)
            match_state[node.node_id] = state
            if state == "MISMATCH":
                result.excluded_mismatch.append(node.node_id)
            elif state == "MATCH":
                matched_ids.add(node.node_id)
            else:
                underspec_ids.add(node.node_id)

        # If pre-indexed `scope_edges` are not passed (e.g., `3b_group` flat non-graph control),
        # compute exact pairwise scope relations on-the-fly over the retrieved `live` candidate set
        # so both arms share identical adjudicator rules without leaking graph edges into `3b_group`.
        effective_edges: list[Any]
        if scope_edges is not None:
            effective_edges = list(scope_edges)
        else:
            from .schema import ScopeEdge

            effective_edges = []
            for i in range(len(live)):
                for j in range(i + 1, len(live)):
                    u, v = live[i], live[j]
                    if u.owner != v.owner or not is_comparison_slot(u.slot) or normalize_key(u.slot) != normalize_key(v.slot):
                        continue
                    rel, src_id, dst_id = decide_node_pair_relation(v, u, explicit_override=False)
                    if rel in ("SUBSUME_EXCEPTION", "CONFLICT", "COEXIST_DISJOINT"):
                        effective_edges.append(
                            ScopeEdge(
                                edge_id=f"ONTF_{i}_{j}",
                                relation=rel,
                                src_node_id=src_id,
                                dst_node_id=dst_id,
                                slot=u.slot,
                                reason=f"{rel} on slot '{u.slot}'",
                            )
                        )

        # Step 2: Apply directional SUBSUME_EXCEPTION (specific active child overrides conflicting parent slot)
        suppressed_parents: set[str] = set()
        for se in effective_edges:
            if se.relation == "SUBSUME_EXCEPTION":
                parent_id, child_id = se.src_node_id, se.dst_node_id
                if parent_id in matched_ids and child_id in matched_ids:
                    p_node, c_node = by_id[parent_id], by_id[child_id]
                    if normalize_key(p_node.slot) == normalize_key(c_node.slot):
                        suppressed_parents.add(parent_id)
                        result.suppressed_by_exception.append((parent_id, child_id))

        # Step 3: Conflict-First Precedence — unresolved same-slot conflicts among applicable nodes
        # (including hybrid queries that activate two mutually conflicting rules!) take precedence over MATCH.
        conflicted_node_ids: set[str] = set()
        seen_pairs: set[tuple[str, str]] = set()

        # 3a. Explicit CONFLICT edges whose endpoints are both MATCH or UNDERSPECIFIED
        for se in effective_edges:
            if se.relation == "CONFLICT":
                u, v = se.src_node_id, se.dst_node_id
                if u in by_id and v in by_id and match_state[u] != "MISMATCH" and match_state[v] != "MISMATCH":
                    if u in suppressed_parents or v in suppressed_parents:
                        continue
                    pair = tuple(sorted((u, v)))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        result.clarify_conflicts.append((by_id[u], by_id[v], se.reason or "Same-slot unresolved conflict"))
                        conflicted_node_ids.update(pair)

        # 3b. Hybrid query collision: two COEXIST_DISJOINT rules BOTH match a compound query (e.g., business+family)
        for se in effective_edges:
            if se.relation == "COEXIST_DISJOINT":
                u, v = se.src_node_id, se.dst_node_id
                if u in matched_ids and v in matched_ids:
                    nu, nv = by_id[u], by_id[v]
                    if normalize_key(nu.slot) == normalize_key(nv.slot) and normalize_key(nu.value) != normalize_key(nv.value):
                        pair = tuple(sorted((u, v)))
                        if pair not in seen_pairs:
                            seen_pairs.add(pair)
                            reason = f"Hybrid query activates mutually distinct rules on slot '{nu.slot}'"
                            result.clarify_conflicts.append((nu, nv, reason))
                            conflicted_node_ids.update(pair)

        # Step 4: Partition remaining MATCH and UNDERSPECIFIED candidates
        for nid in matched_ids:
            if nid in suppressed_parents or nid in conflicted_node_ids:
                continue
            node = by_id[nid]
            if normalize_key(node.slot) in override_slots and node.rule_kind == "soft_preference":
                # Current explicit temporary instruction overrides default soft preference
                continue
            if node.rule_kind == "hard_constraint":
                result.active_hard.append(node)
            else:
                result.active_soft.append(node)

        for nid in underspec_ids:
            if nid in conflicted_node_ids:
                continue
            result.conditional_branches.append(by_id[nid])

        # Deterministic ranking: strongest qualified support score c(v) descending
        result.active_hard.sort(key=lambda n: (-n.support_score, n.node_id))
        result.active_soft.sort(key=lambda n: (-n.support_score, n.node_id))
        result.conditional_branches.sort(key=lambda n: (-n.support_score, n.node_id))

        if result.clarify_conflicts:
            result.needs_clarification = True
            result.clarification_reasons.extend(r for _, _, r in result.clarify_conflicts)
        if result.conditional_branches:
            # Unbound scopes trigger conditional branching / clarification
            slots = sorted({b.slot or "condition" for b in result.conditional_branches})
            result.needs_clarification = True
            result.clarification_reasons.append(
                f"Unbound scope condition(s) on slot(s): {', '.join(slots)}"
            )

        return result
