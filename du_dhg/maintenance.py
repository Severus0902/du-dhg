"""Deterministic AND/OR Support-Group Maintenance & Non-Collateral Local Retraction.

Guarantees:
  1. Single-hyperedge qualification bit:
       B_h = 1 iff entailment_passed AND every premise atom a in G_h is active
       AND satisfies any required predicate value for hyperedge h.
  2. Node support bit & strongest qualified support score (no edge-independence assumption):
       B_v = OR_{h -> v} B_h
       c(v) = max_{h -> v : B_h = 1} p_hat_h   (strictly 0.0 when no h has B_h = 1)
  3. Same-turn atomic isolation:
       Retracting or narrowing atom a_2 from turn S14 NEVER touches sibling atom a_1
       from the same turn S14.
  4. Alternative support group preservation (OR semantics):
       If node v has two independent support groups G_1 and G_2, retracting an atom
       only in G_1 flips B_{h1}=0 while keeping B_{h2}=1, so B_v stays 1 and c(v)
       recomputes cleanly from surviving qualified hyperedges.
  5. Inverted-index locality:
       Only hyperedges touching the modified atom(s) and their target nodes are recomputed;
       every operation updates exact cost telemetry counters.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .schema import AtomicFact, DUDHGBank, SupportHyperedge, atom_premise_fingerprint, normalize_key

ReverifyFn = Callable[[DUDHGBank, SupportHyperedge, AtomicFact], bool]


@dataclass
class MaintenanceReport:
    """Audit trail of a single local update/retraction event."""
    trigger_atom_ids: list[str] = field(default_factory=list)
    recomputed_hyperedges: list[str] = field(default_factory=list)
    retracted_nodes: list[str] = field(default_factory=list)
    retained_via_alternative: list[str] = field(default_factory=list)
    preserved_sibling_atoms: list[str] = field(default_factory=list)
    reverified_hyperedges: list[str] = field(default_factory=list)
    skipped_inactive_atoms: list[str] = field(default_factory=list)
    score_changes: dict[str, tuple[float, float]] = field(default_factory=dict)


def evaluate_hyperedge(bank: DUDHGBank, hedge: SupportHyperedge) -> int:
    """Compute B_h in {0, 1} for a single AND support group hyperedge.

    Fail-Closed Guarantee on Partial Narrowing (v3.3):
      1. Every premise atom must exist and have `status == "active"`.
      2. If `required_atom_values[aid]` is specified, `atom.value` must match it.
      3. For ANY derived hyperedge (`target.derived` or `len(premise_atom_ids) >= 2`),
         ALWAYS compare current composite `atom_premise_fingerprint(atom)` (value + proposition + scope)
         against creation-time `premise_value_snapshots[aid]`—even when `required_atom_values`
         was provided OR when `atom.value` stayed identical under a proposition rewrite!
         Any unverified mutation deterministically fails closed (`B_h = 0`, `needs_reverification = True`).
      4. For non-derived single-atom hyperedges whose shared target node has multiple OR groups,
         a narrowed atom's hyperedge also fails closed if its snapshot diverged so sibling OR
         support groups are never corrupted in place!
    """
    if not hedge.entailment_passed or not hedge.premise_atom_ids:
        hedge.qualified_bit = 0
        return 0

    target = bank.nodes.get(hedge.target_node_id)
    is_derived = bool((target and target.derived) or len(hedge.premise_atom_ids) >= 2)
    is_shared_or_node = len(bank.node_to_hyperedges.get(hedge.target_node_id, [])) > 1

    for aid in hedge.premise_atom_ids:
        atom = bank.atoms.get(aid)
        if atom is None:
            hedge.qualified_bit = 0
            return 0
        if atom.status != "active":
            hedge.qualified_bit = 0
            return 0

        # 1. Explicit predicate check (e.g., requires API P unreachable)
        req_val = hedge.required_atom_values.get(aid)
        if req_val is not None:
            if normalize_key(atom.value) != normalize_key(req_val):
                hedge.qualified_bit = 0
                hedge.needs_reverification = True
                return 0

        # 2. Composite snapshot check (catches same-value proposition rewrites AND omitted predicates!)
        if is_derived or is_shared_or_node:
            cur_fp = atom_premise_fingerprint(atom)
            snap = hedge.premise_value_snapshots.get(aid)
            if snap is not None and snap != cur_fp:
                hedge.qualified_bit = 0
                hedge.needs_reverification = True
                return 0
            if atom.narrowed and snap is None:
                hedge.qualified_bit = 0
                hedge.needs_reverification = True
                return 0

    hedge.qualified_bit = 1
    hedge.needs_reverification = False
    return 1


def recompute_node(bank: DUDHGBank, node_id: str) -> tuple[int, float]:
    """Recompute (B_v, c(v)) for `node_id` from its incoming hyperedges."""
    node = bank.nodes[node_id]
    hids = bank.node_to_hyperedges.get(node_id, [])
    best = 0.0
    any_q = False
    for hid in hids:
        h = bank.hyperedges[hid]
        if h.qualified_bit == 1:
            any_q = True
            if h.confidence > best:
                best = h.confidence
    node.support_bit = 1 if any_q else 0
    node.support_score = round(best, 4) if any_q else 0.0
    return node.support_bit, node.support_score


def propagate_from_atoms(bank: DUDHGBank, modified_atom_ids: list[str]) -> MaintenanceReport:
    """Local inverted-index propagation from a set of changed atoms."""
    report = MaintenanceReport(trigger_atom_ids=list(modified_atom_ids))
    bank.stats["local_recalculations"] += 1

    # Record preserved sibling atoms from the same raw turn(s) (non-collateral proof!)
    touched_sources = {
        bank.atoms[aid].source_id for aid in modified_atom_ids if aid in bank.atoms
    }
    mod_set = set(modified_atom_ids)
    for sid in touched_sources:
        for sib_aid in bank.atoms_by_source.get(sid, []):
            if sib_aid not in mod_set and bank.atoms[sib_aid].status == "active":
                report.preserved_sibling_atoms.append(sib_aid)

    affected_hids: set[str] = set()
    for aid in modified_atom_ids:
        affected_hids.update(bank.atom_to_hyperedges.get(aid, set()))

    affected_nodes: set[str] = set()
    for hid in sorted(affected_hids):
        hedge = bank.hyperedges[hid]
        evaluate_hyperedge(bank, hedge)
        report.recomputed_hyperedges.append(hid)
        affected_nodes.add(hedge.target_node_id)
        bank.stats["hyperedges_recomputed"] += 1

    for nid in sorted(affected_nodes):
        node = bank.nodes[nid]
        old_bit, old_score = node.support_bit, node.support_score
        new_bit, new_score = recompute_node(bank, nid)
        if (old_score != new_score) or (old_bit != new_bit):
            report.score_changes[nid] = (old_score, new_score)
        if old_bit == 1 and new_bit == 0:
            report.retracted_nodes.append(nid)
            bank.stats["nodes_retracted"] += 1
        elif new_bit == 1:
            # Check if at least one hyperedge failed yet node survived via an alternative group
            hids = bank.node_to_hyperedges.get(nid, [])
            if any(bank.hyperedges[h].qualified_bit == 0 for h in hids):
                report.retained_via_alternative.append(nid)

    return report


def retract_atom(
    bank: DUDHGBank,
    atom_id: str,
    *,
    by_source_id: str,
    reason: str = "",
    new_status: str = "revoked",
) -> MaintenanceReport:
    """Retract or supersede a single atom without touching sibling atoms in the same turn."""
    atom = bank.atoms.get(atom_id)
    if atom is None:
        return MaintenanceReport()
    atom.status = new_status
    atom.overridden_by = by_source_id
    atom.override_reason = reason
    return propagate_from_atoms(bank, [atom_id])


def narrow_atom_condition(
    bank: DUDHGBank,
    atom_id: str,
    *,
    new_value: str,
    new_proposition: str,
    by_source_id: str,
    reason: str = "",
    reverify_fn: ReverifyFn | None = None,
) -> MaintenanceReport:
    """Partial-domain narrowing (e.g., S18 narrows 'intranet_only' -> 'intranet_plus_approved_api_p').

    Guarantees (v3.3):
      1. NEVER resurrects a `revoked` or `superseded` atom (returns early with `skipped_inactive_atoms`).
      2. Active atom stays active with updated value/proposition and `narrowed=True`
         (so L0 rendering NEVER leaks the stale pre-narrowing raw sentence into Reader!).
      3. Single-atom non-derived promoted nodes backed SOLELY by this atom (only 1 incoming hyperedge)
         synchronize to the narrowed value/proposition and refresh their composite snapshot.
         If a non-derived node is shared by multiple OR support groups (`len(hids) > 1`), it is NOT
         mutated in place—instead this atom's hyperedge fails closed while intact OR siblings survive!
      4. Derived hyperedges depending on this atom fail closed (`B_h = 0`) on ANY value or proposition
         rewrite (even same-value rewrites!), unless `reverify_fn` explicitly re-certifies entailment.
    """
    atom = bank.atoms.get(atom_id)
    if atom is None:
        return MaintenanceReport()
    # Anti-resurrection guard: NEVER turn a revoked/superseded atom back to active via NARROWS!
    if atom.status != "active":
        return MaintenanceReport(skipped_inactive_atoms=[atom_id])

    if not atom.original_proposition:
        atom.original_proposition = atom.proposition
    atom.value = new_value
    atom.proposition = new_proposition
    atom.status = "active"
    atom.narrowed = True
    atom.overridden_by = by_source_id
    atom.override_reason = reason

    new_fp = atom_premise_fingerprint(atom)
    reverified: list[str] = []

    for hid in sorted(bank.atom_to_hyperedges.get(atom_id, set())):
        hedge = bank.hyperedges[hid]
        node = bank.nodes.get(hedge.target_node_id)
        incoming_hids = bank.node_to_hyperedges.get(hedge.target_node_id, [])
        is_sole_single_atom_node = bool(
            node and not node.derived and hedge.premise_atom_ids == [atom_id] and len(incoming_hids) == 1
        )
        if is_sole_single_atom_node and node is not None:
            node.value = new_value
            node.proposition = new_proposition
            node.version += 1
            hedge.premise_value_snapshots[atom_id] = new_fp
            if atom_id in hedge.required_atom_values:
                hedge.required_atom_values[atom_id] = new_value
        elif reverify_fn is not None:
            # Optional re-verification hook for derived or multi-OR hyperedges under partial narrowing
            if reverify_fn(bank, hedge, atom):
                hedge.premise_value_snapshots[atom_id] = new_fp
                if atom_id in hedge.required_atom_values:
                    hedge.required_atom_values[atom_id] = new_value
                reverified.append(hid)

    report = propagate_from_atoms(bank, [atom_id])
    report.reverified_hyperedges.extend(reverified)
    return report
