"""Unified Graph Data Structures for du-dhg (DU-DHG + Provenance).

Graph tuple:
    G_t = (V_raw, V_atom, V_hub, V_cons, E_dep, E_rel, E_state)

Layers:
  - L0 (V_raw): Immutable read-only raw dialogue / behavior log units (`U000, ...`).
  - L1 (V_atom + V_hub): Fine-grained atomic facts (multiple independent atoms per turn,
    preventing same-turn collateral deletion) enriched with structured provenance fields
    (`interaction_type`, `owner`, `rationale`, `forbidden_scope`, `triggers`), explicit
    `scope`, comparison `slot`, and filtered canonical anchor hubs (`V_hub`).
  - L2 (V_cons + E_dep + E_rel): Upper conditional preferences & constraints backed by
    AND/OR derivational hyperedges (`E_dep`) and 5-way scope relation edges (`E_rel`).
  - Flat Multi-Key Group Index (`group_index`): Enables strict same-pool comparison
    between the strong flat relational baseline (`3b-group`) and typed graph expansion (`Arm 4`).
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any

INTERACTION_TYPES = (
    "user_self_sharing",
    "user_editing_own_text",
    "third_party_text_task",
    "withdrawal_request",
    "general_qa",
)
OWNER_TYPES = ("self", "companion", "other_in_text")
EPISTEMIC_TYPES = ("confirmed_long_term", "one_time_event", "tentative")
RULE_KINDS = ("soft_preference", "hard_constraint", "fact", "goal", "withdrawal")
SCOPE_RELATIONS = (
    "COEXIST_DISJOINT",
    "SUBSUME_EXCEPTION",
    "OVERLAP_COEXIST",
    "REVISE_SAME_SCOPE",
    "CONFLICT",
)

# Generic stopwords barred from serving as cross-session projection anchors (prevents false joins)
BANNED_ANCHORS = {
    "user", "self", "assistant", "client", "customer", "system", "meeting", "project",
    "task", "item", "thing", "issue", "time", "today", "tomorrow", "next week", "week",
    "用户", "自己", "助手", "客户", "系统", "会议", "项目", "任务", "问题", "事情", "下周", "明天", "今天",
}


def normalize_key(text: str) -> str:
    """Canonical lowercase key normalization for entities, slots, and anchor hubs."""
    s = unicodedata.normalize("NFKC", (text or "")).strip().casefold()
    s = re.sub(r"\s+", " ", s)
    return s


# Strict bijective single-valued functional-attribute synonym table:
# Merges ONLY exact lexical/bilingual synonyms of the SAME single-valued comparison slot.
# Orthogonal attributes (e.g., `上班时间` vs `下班时间` vs `会议次数上限`; `入睡时间` vs `起床时间`)
# are strictly separate slots so coexisting constraints NEVER falsely conflict!
_FUNCTIONAL_SLOT_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("work_start_time", ("work_start_time", "start_time", "上班时间", "开工时间")),
    ("work_end_time", ("work_end_time", "off_work_time", "下班时间")),
    ("work_hours", ("work_hours", "working_hours", "office_hours", "工作时间", "工作时段")),
    ("meeting_limit", ("meeting_limit", "meeting_cap", "max_meetings", "max_daily_meetings", "daily_meeting_limit", "会议次数上限", "每日会议上限", "会议上限")),
    ("bedtime", ("bedtime", "sleep_time", "sleep_start", "lights_out", "入睡时间", "就寝时间", "睡觉时间")),
    ("wake_time", ("wake_time", "wakeup_time", "wake_up_time", "get_up_time", "起床时间", "醒来时间")),
    ("sleep_duration", ("sleep_duration", "sleep_hours", "睡眠时长")),
    ("hotel_choice", ("hotel_choice", "hotel_preference", "lodging_choice", "accommodation_choice", "酒店选择", "酒店偏好", "住宿偏好")),
    ("budget_limit", ("budget_limit", "budget_cap", "spending_limit", "cost_limit", "预算上限", "消费上限", "开销上限")),
    ("dietary_restriction", ("dietary_restriction", "diet_restriction", "饮食禁忌", "忌口")),
    ("beverage_preference", ("beverage_preference", "coffee_preference", "drink_preference", "饮品偏好", "咖啡偏好")),
    ("home_decor_palette", ("home_decor_palette", "decor_color", "home_decor_color", "color_palette", "家居配色", "装修色调")),
    ("summary_format", ("summary_format", "report_format", "汇报格式", "摘要格式")),
    ("language", ("language", "report_language", "output_language", "汇报语言", "输出语言")),
    ("network_access", ("network_access", "network_policy", "网络访问", "网络限制")),
    ("venue", ("venue", "meeting_venue", "location_venue", "会议室", "场地")),
)

_ALIAS_TO_CANONICAL_SLOT: dict[str, str] = {}
for _canon, _aliases in _FUNCTIONAL_SLOT_ALIASES:
    for _al in _aliases:
        _ALIAS_TO_CANONICAL_SLOT[normalize_key(_al)] = _canon
        _ALIAS_TO_CANONICAL_SLOT[re.sub(r"[\s\-]+", "_", normalize_key(_al))] = _canon

# Optional coarse topical buckets for telemetry/reporting ONLY (never used for conflict detection!)
_TOPIC_BUCKET_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("inventory_ops", ("inventory", "warehouse", "stock", "盘点", "仓库", "库存", "物流")),
    ("work_schedule", ("work", "meeting", "schedule", "routine", "pomodoro", "focus", "工作", "会议", "日程", "专注")),
    ("health_medical", ("health", "medical", "sleep", "pain", "stomach", "injury", "wrist", "therapy", "健康", "医疗", "睡眠", "运动")),
    ("diet_nutrition", ("diet", "food", "meal", "coffee", "drink", "饮食", "餐", "咖啡")),
    ("finance_budget", ("finance", "saving", "budget", "expense", "spending", "预算", "开销", "储蓄")),
    ("family_parenting", ("family", "parent", "child", "spouse", "家庭", "父母", "孩子", "亲子")),
    ("travel_hotel", ("hotel", "travel", "trip", "flight", "酒店", "出差", "旅行")),
    ("home_living", ("home", "decor", "furniture", "apartment", "家居", "装修")),
)


def infer_topic_bucket(slot: str, entity: str = "", proposition: str = "") -> str:
    """Coarse topical label for analytics/grouping ONLY (never used as mutual-exclusion slot)."""
    haystack = normalize_key(f"{slot} {entity} {proposition}")
    for bucket, kws in _TOPIC_BUCKET_RULES:
        if any(kw in haystack for kw in kws):
            return bucket
    return "general"


GENERIC_SLOTS = {
    "",
    "general",
    "other",
    "misc",
    "none",
    "unknown",
    "preference",
    "constraint",
    "fact",
    "goal",
    "withdrawal",
    "soft_preference",
    "hard_constraint",
    "user_preference",
    "self_preference",
    "derived_requirement",
    "derived_constraint",
}


def is_comparison_slot(slot: str) -> bool:
    """True iff `slot` is a meaningful functional comparison attribute (not an empty/generic placeholder)."""
    return normalize_key(slot) not in GENERIC_SLOTS


def canonicalize_slot(raw_slot: str, *, entity: str = "", proposition: str = "") -> str:
    """Normalize a functional comparison slot using strict synonym mapping only.

    Orthogonal attributes (e.g., `上班时间` vs `会议次数上限`) remain distinct slots so
    coexisting constraints never trigger false same-slot `CONFLICT` edges.
    Empty or generic placeholder slots return `""` so unrelated nodes never form a clique.
    """
    _ = (entity, proposition)  # Retained in signature for caller compatibility
    ns = normalize_key(raw_slot)
    if ns in GENERIC_SLOTS:
        return ""
    ns_snake = re.sub(r"[\s\-]+", "_", ns)
    if ns in _ALIAS_TO_CANONICAL_SLOT:
        return _ALIAS_TO_CANONICAL_SLOT[ns]
    if ns_snake in _ALIAS_TO_CANONICAL_SLOT:
        return _ALIAS_TO_CANONICAL_SLOT[ns_snake]
    return ns_snake if ns.isascii() else ns


def atom_premise_fingerprint(atom: "AtomicFact") -> str:
    """Composite fingerprint over value, proposition, and scope.

    Guarantees that even a same-value proposition rewrite during partial narrowing
    changes the fingerprint and deterministically fails-closed derived hyperedges!
    """
    scope_part = "|".join(
        f"{normalize_key(k)}={normalize_key(v)}"
        for k, v in sorted((atom.scope or {}).items())
    )
    return f"v={normalize_key(atom.value)}||p={normalize_key(atom.proposition)}||s={scope_part}"


def is_provenance_grounded(provenance: str, raw_text: str) -> bool:
    """Verify `scope_provenance` is genuinely grounded in the source raw turn text.

    Accepts exact normalized substring match OR >=80% meaningful token coverage inside `raw_text`,
    blocking arbitrary/fabricated non-empty provenance strings from creating spurious DISJOINT/SUBSUME edges.
    """
    np = normalize_key(provenance)
    nr = normalize_key(raw_text)
    if not np or not nr:
        return False
    if np in nr:
        return True
    # Extract meaningful Latin words (len>=2) and CJK bigrams/chars
    latin_toks = [t for t in re.findall(r"[a-z0-9_]+", np) if len(t) >= 2]
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", np)
    cjk_bigrams = [cjk_chars[i] + cjk_chars[i + 1] for i in range(len(cjk_chars) - 1)]
    units = latin_toks + (cjk_bigrams if cjk_bigrams else cjk_chars)
    if not units:
        return False
    matched = sum(1 for u in units if u in nr)
    return (matched / len(units)) >= 0.8


def is_valid_anchor(anchor: str) -> bool:
    """Reject empty, single-char ASCII, or overly generic words as projection anchors."""
    norm = normalize_key(anchor)
    if not norm or norm in BANNED_ANCHORS:
        return False
    if norm.isascii() and len(norm) < 2:
        return False
    return True


def is_same_as_speaker(owner_name: str, speaker_name: str, aliases: tuple[str, ...] = ()) -> bool:
    """Self-consistency guard: an owner_name referring to the speaker cannot be `other_in_text`."""
    def _words(name: str) -> list[str]:
        ws = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", name or "").casefold())
        if ws and ws[0] in {"dr", "mr", "mrs", "ms", "prof", "sir"}:
            ws = ws[1:]
        return ws

    owner = _words(owner_name)
    speaker = _words(speaker_name)
    if not owner or not speaker:
        return False
    if " ".join(owner) in {"user", "self", "me", "i", "myself", "the user", "speaker", "我", "本人"}:
        return True
    return owner == speaker or any(owner == _words(a) for a in aliases)


def raw_fact_spans(text: str, domain: str = "persona") -> list[str]:
    """Split an unindexed raw turn into verbatim sentence spans for span-level retirement."""
    if domain == "persona":
        text = re.split(r"\nAssistant\s*:", text, maxsplit=1, flags=re.I)[0]
    sentences = re.split(r"(?<=[.!?;])\s+|(?<=[。！？；])|\n+", text or "")
    return list(dict.fromkeys(s.strip() for s in sentences if s.strip()))


@dataclass
class RawUnit:
    """L0 immutable dialogue turn or behavior log entry (`V_raw`)."""
    source_id: str
    text: str
    timestamp: str = ""
    session_id: str = ""
    speaker: str = "user"
    unit_type: str = "dialogue"  # "dialogue" | "log"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RawUnit":
        return cls(**d)


@dataclass
class AtomicFact:
    """L1 independent atomic fact (`V_atom`) combining structured provenance + 5 universal fields."""
    atom_id: str
    source_id: str
    proposition: str
    owner: str = "self"
    owner_name: str = "user"
    interaction_type: str = "user_self_sharing"
    rule_kind: str = "fact"          # soft_preference | hard_constraint | fact | goal | withdrawal
    entity: str = ""                 # canonical subject/target entity
    slot: str = ""                   # comparison slot (e.g., "hotel_choice", "network_access", "venue")
    value: str = ""                  # normalized rule value / polarity for same-slot comparison
    scope: dict[str, str] = field(default_factory=dict)  # explicit applicability conditions
    scope_provenance: str = ""       # verbatim span justifying scope (anti-spurious-split guard)
    scope_provenance_verified: bool = True  # verified grounded in source raw unit text!
    valid_interval: str = "open"     # temporal validity window
    anchors: list[str] = field(default_factory=list)     # canonical projection anchor keys
    epistemic: str = "confirmed_long_term"
    confidence: float = 0.85
    is_withdrawal: bool = False
    rationale: str = ""
    forbidden_scope: str = ""
    triggers: list[str] = field(default_factory=list)
    status: str = "active"           # active | revoked | superseded | narrowed
    narrowed: bool = False           # True after partial-domain narrowing (blocks stale raw L0 leakage!)
    original_proposition: str = ""   # Pre-narrowing proposition for audit provenance
    overridden_by: str | None = None
    override_reason: str = ""
    timestamp: str = ""

    def search_text(self) -> str:
        """Compact searchable text for Dual-Channel L2 indexing & cross-encoder reranking."""
        scope_str = ", ".join(f"{k}={v}" for k, v in sorted(self.scope.items()))
        triggers_str = "; ".join(self.triggers)
        w_flag = " [WITHDRAWAL/FORGET]" if self.is_withdrawal else ""
        parts = [
            f"Owner: {self.owner} ({self.owner_name}){w_flag} | Kind: {self.rule_kind} | Slot: {self.slot}",
            f"Fact: {self.proposition}",
        ]
        if scope_str:
            parts.append(f"Scope: {scope_str}")
        if self.forbidden_scope:
            parts.append(f"Constraint: {self.forbidden_scope}")
        if triggers_str:
            parts.append(f"Triggers: {triggers_str}")
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AtomicFact":
        return cls(**d)


@dataclass
class ConditionalNode:
    """L2 upper conditional preference or derived constraint (`V_cons`)."""
    node_id: str
    proposition: str
    rule_kind: str = "hard_constraint"  # soft_preference | hard_constraint | goal
    owner: str = "self"
    owner_name: str = "user"
    entity: str = ""
    slot: str = ""
    value: str = ""
    scope: dict[str, str] = field(default_factory=dict)
    scope_provenance: str = ""
    scope_provenance_source_id: str = ""
    scope_provenance_verified: bool = True
    triggers: list[str] = field(default_factory=list)
    rationale: str = ""
    forbidden_scope: str = ""
    # Maintained deterministically by maintenance.py (never hand-edited ad hoc)
    support_bit: int = 1               # B_v = OR_h B_h in {0, 1}
    support_score: float = 0.0         # c(v) = max_{h: B_h=1} p_hat_h (0.0 iff B_v == 0)
    temporal_active: bool = True
    conflicted: bool = False
    conflict_partners: list[str] = field(default_factory=list)
    derived: bool = False              # True if synthesized from multi-premise conjunction
    version: int = 1
    timestamp: str = ""

    def search_text(self) -> str:
        scope_str = ", ".join(f"{k}={v}" for k, v in sorted(self.scope.items()))
        triggers_str = "; ".join(self.triggers)
        parts = [
            f"[{self.rule_kind} | slot={self.slot} | owner={self.owner}({self.owner_name})] {self.proposition}"
        ]
        if scope_str:
            parts.append(f"Scope: {scope_str}")
        if triggers_str:
            parts.append(f"Triggers: {triggers_str}")
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ConditionalNode":
        return cls(**d)


@dataclass
class SupportHyperedge:
    """Inter-layer AND/OR derivational hyperedge (`E_dep`): G_h -> node_id."""
    edge_id: str
    target_node_id: str
    premise_atom_ids: list[str]         # Logical sufficient support group G_h (AND)
    discovery_path_atoms: list[str] = field(default_factory=list)  # Discovery bridge (separate from logic!)
    rule_version: str = "v1"
    entailment_passed: bool = True
    confidence: float = 0.85            # p_hat_h
    qualified_bit: int = 1              # B_h in {0, 1}
    rationale: str = ""
    # Optional explicit predicate condition on a premise atom's value (e.g., requires API P unreachable)
    required_atom_values: dict[str, str] = field(default_factory=dict)
    # Automatic creation-time premise value/proposition snapshots: guarantees fail-closed retraction
    # of derived hyperedges after premise narrowing even when `required_atom_values` is omitted!
    premise_value_snapshots: dict[str, str] = field(default_factory=dict)
    needs_reverification: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SupportHyperedge":
        return cls(**d)


@dataclass
class ScopeEdge:
    """Intra-layer upper applicability relation edge (`E_rel`)."""
    edge_id: str
    relation: str                       # One of SCOPE_RELATIONS
    src_node_id: str                    # For SUBSUME_EXCEPTION: parent general rule; REVISE: newer version
    dst_node_id: str                    # For SUBSUME_EXCEPTION: child exception; REVISE: older version
    slot: str = ""
    reason: str = ""
    provenance: str = ""                # Verbatim evidence justifying scope difference

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScopeEdge":
        return cls(**d)


@dataclass
class StateEdge:
    """L0/L1 precision revocation or supersession edge (`E_state`)."""
    relation: str                       # "REVOKES" | "SUPERSEDES"
    from_source_id: str
    target_source_id: str
    target_atom_id: str = ""
    target_quote: str = ""
    reason: str = ""
    gate_score: float = 0.0
    fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StateEdge":
        return cls(**d)


class DUDHGBank:
    """Unified graph bank supporting BOTH `Arm 4 (Graph)` and `3b-group (Flat Multi-Key Control)`.

    Both arms share the EXACT same `raw_units`, `atoms`, `nodes`, `hyperedges`,
    AND/OR inverted maintenance, and scope adjudicator—differing ONLY in whether
    read-time expansion uses multi-key flat grouping (`3b-group`) or typed 1-hop
    scope edges (`Arm 4`).
    """

    def __init__(self, domain: str = "unified", user_id: str = "default"):
        self.domain = domain
        self.user_id = user_id
        self.write_lock = threading.Lock()

        # L0: Read-only raw archive
        self.raw_units: list[RawUnit] = []
        self.raw_by_id: dict[str, RawUnit] = {}
        self.unit_meta: dict[str, dict[str, Any]] = {}
        self.revoked_units: dict[str, dict[str, Any]] = {}
        self.superseded_units: dict[str, dict[str, Any]] = {}

        # L1: Atomic facts & canonical anchor hubs
        self.atoms: dict[str, AtomicFact] = {}
        self.atoms_by_source: dict[str, list[str]] = {}
        self.hub_to_atoms: dict[str, list[str]] = {}     # V_hub: anchor_key -> [atom_id]

        # L2: Upper conditional nodes, AND/OR hyperedges, 5-way scope edges
        self.nodes: dict[str, ConditionalNode] = {}
        self.hyperedges: dict[str, SupportHyperedge] = {}
        self.scope_edges: list[ScopeEdge] = []
        self.state_edges: list[StateEdge] = []

        # Deterministic Inverted Indices (shared by 3b-group and Arm 4)
        self.atom_to_hyperedges: dict[str, set[str]] = {}
        self.node_to_hyperedges: dict[str, list[str]] = {}
        self.node_adj_scope_edges: dict[str, list[ScopeEdge]] = {}

        # Multi-key flat grouping index (for 3b-group strong non-graph control)
        # Keys: ("slot", norm_slot), ("entity", norm_entity), ("owner_slot", owner:norm_slot)
        self.flat_groups: dict[tuple[str, str], list[str]] = {}

        # Optional dense vector caches (plain list[list[float]] for zero-numpy portability)
        self.raw_vecs: list[list[float]] = []
        self.atom_vecs: dict[str, list[float]] = {}
        self.node_vecs: dict[str, list[float]] = {}

        # Telemetry counters (including maintenance & verification budgets)
        self.stats: dict[str, int] = {
            "total_units": 0,
            "atoms_created": 0,
            "nodes_created": 0,
            "derived_nodes_created": 0,
            "hyperedges_created": 0,
            "scope_edges_created": 0,
            "state_edges_created": 0,
            "bridge_candidates_generated": 0,
            "bridge_candidates_verified": 0,
            "bridge_rejected_invalid_premises": 0,
            "local_recalculations": 0,
            "hyperedges_recomputed": 0,
            "nodes_retracted": 0,
        }
        self.writer_traces: list[dict[str, Any]] = []
        self.scope_traces: list[dict[str, Any]] = []

    def next_atom_id(self) -> str:
        return f"A{len(self.atoms) + 1:04d}"

    def next_node_id(self) -> str:
        return f"C{len(self.nodes) + 1:04d}"

    def next_hyperedge_id(self) -> str:
        return f"H{len(self.hyperedges) + 1:04d}"

    def next_scope_edge_id(self) -> str:
        return f"SE{len(self.scope_edges) + 1:04d}"

    def add_raw_unit(self, unit: RawUnit) -> None:
        if unit.source_id in self.raw_by_id:
            return
        self.raw_units.append(unit)
        self.raw_by_id[unit.source_id] = unit
        self.stats["total_units"] += 1

    def add_atom(self, atom: AtomicFact) -> None:
        self.atoms[atom.atom_id] = atom
        self.atoms_by_source.setdefault(atom.source_id, []).append(atom.atom_id)
        for raw_anchor in atom.anchors:
            if is_valid_anchor(raw_anchor):
                key = normalize_key(raw_anchor)
                bucket = self.hub_to_atoms.setdefault(key, [])
                if atom.atom_id not in bucket:
                    bucket.append(atom.atom_id)
        # Also index entity as an anchor if valid
        if is_valid_anchor(atom.entity):
            ekey = normalize_key(atom.entity)
            bucket = self.hub_to_atoms.setdefault(ekey, [])
            if atom.atom_id not in bucket:
                bucket.append(atom.atom_id)
        self.stats["atoms_created"] += 1

    def add_node(self, node: ConditionalNode) -> None:
        self.nodes[node.node_id] = node
        self.node_to_hyperedges.setdefault(node.node_id, [])
        self._index_node_flat_groups(node)
        self.stats["nodes_created"] += 1
        if node.derived:
            self.stats["derived_nodes_created"] += 1

    def _index_node_flat_groups(self, node: ConditionalNode) -> None:
        keys: list[tuple[str, str]] = []
        if is_comparison_slot(node.slot):
            ns = normalize_key(node.slot)
            keys.append(("slot", ns))
            keys.append(("owner_slot", f"{node.owner}:{ns}"))
        if node.entity and is_valid_anchor(node.entity):
            keys.append(("entity", normalize_key(node.entity)))
        for key in keys:
            bucket = self.flat_groups.setdefault(key, [])
            if node.node_id not in bucket:
                bucket.append(node.node_id)

    def add_hyperedge(self, hedge: SupportHyperedge) -> None:
        # Automatically capture creation-time composite premise fingerprints (value + proposition + scope)
        # so derived hyperedges fail closed upon ANY premise narrowing—even same-value rewrites!
        for aid in hedge.premise_atom_ids:
            if aid not in hedge.premise_value_snapshots and aid in self.atoms:
                hedge.premise_value_snapshots[aid] = atom_premise_fingerprint(self.atoms[aid])
        self.hyperedges[hedge.edge_id] = hedge
        self.node_to_hyperedges.setdefault(hedge.target_node_id, []).append(hedge.edge_id)
        for aid in hedge.premise_atom_ids:
            self.atom_to_hyperedges.setdefault(aid, set()).add(hedge.edge_id)
        self.stats["hyperedges_created"] += 1

    def add_scope_edge(self, sedge: ScopeEdge) -> None:
        for existing in self.scope_edges:
            if (
                existing.relation == sedge.relation
                and existing.src_node_id == sedge.src_node_id
                and existing.dst_node_id == sedge.dst_node_id
            ):
                return
        self.scope_edges.append(sedge)
        self.node_adj_scope_edges.setdefault(sedge.src_node_id, []).append(sedge)
        self.node_adj_scope_edges.setdefault(sedge.dst_node_id, []).append(sedge)
        if sedge.relation == "CONFLICT":
            n1 = self.nodes.get(sedge.src_node_id)
            n2 = self.nodes.get(sedge.dst_node_id)
            if n1:
                n1.conflicted = True
                if sedge.dst_node_id not in n1.conflict_partners:
                    n1.conflict_partners.append(sedge.dst_node_id)
            if n2:
                n2.conflicted = True
                if sedge.src_node_id not in n2.conflict_partners:
                    n2.conflict_partners.append(sedge.src_node_id)
        self.stats["scope_edges_created"] += 1

    def add_state_edge(self, edge: StateEdge) -> None:
        self.state_edges.append(edge)
        self.stats["state_edges_created"] += 1

    def source_ids_for_node(self, node_id: str) -> list[str]:
        """Collect all verbatim L0 source_ids supporting an upper conditional node."""
        sids: list[str] = []
        for hid in self.node_to_hyperedges.get(node_id, []):
            h = self.hyperedges[hid]
            if h.qualified_bit == 1:
                for aid in h.premise_atom_ids:
                    atom = self.atoms.get(aid)
                    if atom and atom.source_id not in sids:
                        sids.append(atom.source_id)
        return sids

    def content_hash(self) -> str:
        """Deterministic SHA-256 hash over full bank state (proves byte-identical pool sharing)."""
        canonical = json.dumps(self.to_dict(include_vecs=False), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self, include_vecs: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": "du-dhg-v3.4",
            "domain": self.domain,
            "user_id": self.user_id,
            "raw_units": [u.to_dict() for u in self.raw_units],
            "unit_meta": self.unit_meta,
            "revoked_units": self.revoked_units,
            "superseded_units": self.superseded_units,
            "atoms": {k: v.to_dict() for k, v in self.atoms.items()},
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "hyperedges": {k: v.to_dict() for k, v in self.hyperedges.items()},
            "scope_edges": [e.to_dict() for e in self.scope_edges],
            "state_edges": [e.to_dict() for e in self.state_edges],
            "stats": dict(self.stats),
        }
        if include_vecs:
            payload["raw_vecs"] = self.raw_vecs
            payload["atom_vecs"] = self.atom_vecs
            payload["node_vecs"] = self.node_vecs
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DUDHGBank":
        bank = cls(domain=data.get("domain", "unified"), user_id=data.get("user_id", "default"))
        for u in data.get("raw_units", []):
            bank.add_raw_unit(RawUnit.from_dict(u))
        bank.unit_meta = dict(data.get("unit_meta", {}))
        bank.revoked_units = dict(data.get("revoked_units", {}))
        bank.superseded_units = dict(data.get("superseded_units", {}))
        for a in (data.get("atoms") or {}).values():
            bank.add_atom(AtomicFact.from_dict(a))
        for n in (data.get("nodes") or {}).values():
            bank.add_node(ConditionalNode.from_dict(n))
        for h in (data.get("hyperedges") or {}).values():
            bank.add_hyperedge(SupportHyperedge.from_dict(h))
        for se in data.get("scope_edges", []):
            bank.add_scope_edge(ScopeEdge.from_dict(se))
        for st in data.get("state_edges", []):
            bank.add_state_edge(StateEdge.from_dict(st))
        if "raw_vecs" in data:
            bank.raw_vecs = [list(v) for v in (data.get("raw_vecs") or [])]
        if "atom_vecs" in data:
            bank.atom_vecs = {k: list(v) for k, v in (data.get("atom_vecs") or {}).items()}
        if "node_vecs" in data:
            bank.node_vecs = {k: list(v) for k, v in (data.get("node_vecs") or {}).items()}
        bank.stats.update(data.get("stats") or {})
        return bank
