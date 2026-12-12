"""Relation registry: what each learned relation does to a construction.

Design doc §5.3, step S3. A learned library states relations as
``{"<key>": {"decision": <value>, ...}}``. Before this module the flow read
them by key wherever it needed one (``relations["mirror_pairs"]`` in two
places, ``relations.get("uniform_gate_orientation")`` in a third), and one
relation (``centre_fixed_devices``) was learned but never read: unpaired
blocks were soft-centred unconditionally.

Here every relation the flow understands is registered once, with the
decisions it accepts and the effect each decision has. A library relation that
is not registered is an error rather than silently ignored: a newly learned
kind of relation has to say what it does before it can be used. Adding one
means adding an entry here (and, if it needs a new kind of placement
constraint, a constraint kind; design doc §5.3) - not editing the flow.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Tuple


@dataclass(frozen=True)
class RelationEffects:
    """What the learned relations ask of one construction."""

    #: Netlist-symmetric devices are built as mirror images (mirror_space) and
    #: their blocks are constrained as mirror pairs about one axis.
    enforce_mirror_pairs: bool
    #: Gate-bearing blocks keep their gates as built (0/180 degrees, +/- mirror).
    keep_gates: bool
    #: Which symmetry axes the construction level tries, relative to the gates.
    axis_rule: str
    #: Symmetry-axis centring mode for fixed/self-symmetric devices:
    #: 'hard' (all hard-centred), 'soft' (self-symmetric hard, unpaired soft),
    #: 'soft_all' (all softly centred — allows vertical NMOS/PMOS row stacking),
    #: or 'off' (only mirror pairs constrained about the axis).
    centre_fixed_mode: str = "soft"
    #: Electrically tied-off MOS fingers (S == D) are placed on outer chain edges.
    enforce_edge_dummies: bool = True
    #: Contact policy source: 'learned' (from library) or 'full_capacity' (fill
    #: every diffusion segment to a parameterised fraction of PDK capacity).
    contact_density: str = "learned"
    #: Fill fraction for contact_density='full_capacity' (0 < f <= 1.0).
    contact_fill_fraction: float = 1.0
    #: Keep diffusion chains and varactor well islands inside their SPICE
    #: subcircuit instance boundaries.
    isolate_subcircuits: bool = False
    #: Align multi-plane blocks belonging to the same subcircuit instance
    #: (e.g. MIM cap stacked centered over its co-cell varactor).
    co_cell_stack: bool = False
    #: Whether passive varactors (cap_var) may rotate independently of MOS gate
    #: direction ('locked_with_gates' or 'free').
    passive_orientation: str = "locked_with_gates"
    #: Mirrored MOS pair proximity constraint ('off', 'soft', or 'tight').
    mirror_pair_proximity: str = "off"
    #: Margin multiplier in active_space units for mirror_pair_proximity='tight'.
    proximity_margin_active_spaces: float = 4.0
    #: Netlist connectivity wirelength (HPWL) proximity ('off' or 'hpwl').
    net_proximity: str = "off"
    #: Nets with fanout > max_net_fanout are treated as global buses and excluded
    #: from local signal HPWL (no hardcoded supply/ground net names).
    net_proximity_max_fanout: int = 6
    #: Relative integer weight for local signal net HPWL terms.
    net_proximity_weight: int = 1
    #: Relative integer weight pulling blocks of the same leaf subcircuit together.
    subcircuit_colocation_weight: int = 2
    #: Differential pair finger ordering ('grouped', 'interdigitated', 'common_centroid').
    diff_pair_pattern: str = "grouped"
    #: Peripheral passive envelope floorplan ('off' or 'sandwich' — active MOS
    #: core sandwiched between mirrored framing passive pairs).
    passive_envelope: str = "off"
    #: Fractional transverse overhang allowed for active MOS core relative to
    #: framing passive span when passive_envelope='sandwich' (>= 0.0).
    passive_overhang_ratio: float = 0.15
    #: Overall floorplan aspect-ratio window ('off' or 'bounded').
    aspect_ratio: str = "off"
    #: Lower bound on width/height when aspect_ratio='bounded' (> 0).
    aspect_min_ratio: float = 0.5
    #: Upper bound on width/height when aspect_ratio='bounded' (>= min_ratio).
    aspect_max_ratio: float = 2.0
    #: Substrate/well tap & guard-ring mode ('off', 'ptap_ring', 'full').
    guard_ring: str = "off"
    #: Clearance multiplier from core bbox to ptap guard ring (>= 1.0).
    guard_ring_margin_factor: float = 1.0
    #: Contact pitch multiplier along tap bars in cut_space units (>= 1.0).
    guard_ring_contact_pitch_factor: float = 2.0
    #: Inter-block routing-channel reservation mode ('off' or 'reserve').
    routing_channel: str = "off"
    #: Number of metal1 track pitches (metal_width + metal_space) reserved
    #: between adjacent device-plane blocks when routing_channel='reserve'.
    routing_channel_tracks: float = 1.0
    #: Number of metal1 track pitches reserved as a bus corridor between the
    #: active MOS core and framing passive pairs when passive_envelope='sandwich'.
    routing_passive_gap_tracks: float = 2.0
    #: CMOS polarity stratification ('off', 'pmos_top', 'nmos_top'). Places PMOS
    #: and NMOS MOS blocks in separate horizontal bands and automatically
    #: coordinates MOS mirror pairing with horizontal passive envelopes.
    cmos_row_stack: str = "off"
    #: Extra horizontal routing tracks reserved between PMOS and NMOS bands.
    cmos_row_gap_tracks: float = 0.0
    #: Directed port-to-port topological signal-flow progression
    #: ('off', 'left_to_right', 'right_to_left', 'bottom_to_top', 'top_to_bottom').
    signal_flow: str = "off"
    #: Stage-2 soft progression weight for signal_flow ordering.
    signal_flow_weight: int = 2
    #: Minimum BFS stage-rank gap enforcing hard monotonic ordering (0 = soft only).
    signal_flow_hard_gap: int = 2

    @property
    def soft_centre_unpaired(self) -> bool:
        """Backward-compatible flag: True when unpaired fixed blocks are centred."""
        return self.centre_fixed_mode != "off"

    def axes(self) -> Tuple[str, ...]:
        """Axis candidates (absolute directions) implied by ``axis_rule``."""
        if self.axis_rule == "free":
            return ("vertical", "horizontal")
        return ("vertical",) if self.axis_rule == "parallel" else ("horizontal",)

    def effective_contact_policy(self, learned_policy):
        """Return the contact policy actually applied to diffusion segments."""
        if self.contact_density == "full_capacity":
            return {
                "rows": {"kind": "fraction", "f": float(self.contact_fill_fraction)},
                "first_contact_free_margin_fraction": 0.5,
                "source": f"intent:contact_density=full_capacity(f={self.contact_fill_fraction:g})",
            }
        return learned_policy

    def gated_classes(self, default):
        """Device classes that must keep uniform gate orientation."""
        return ("mos",) if self.passive_orientation == "free" else default

    def effective_turn_classes(self, turn_classes):
        """Device classes rotated 90 degrees in fixed-orientation mode."""
        out = tuple(turn_classes)
        if (self.co_cell_stack and self.passive_orientation == "free"
                and "cap_mim" not in out and "cap_var" not in out):
            out = out + ("cap_var",)
        return out

    def unit_mirror_axis(self, cls: str, placement_axis: str | None) -> str:
        """Reflection axis for a mirrored unit, coordinating cmos_row_stack
        with a horizontal framing-passive symmetry axis (MOS mirror pairs sit
        side-by-side horizontally inside their polarity row, so they reflect
        about Y while framing passives reflect about X)."""
        if placement_axis == "horizontal" and self.cmos_row_stack != "off" and cls == "mos":
            return "y"
        return "y" if placement_axis == "vertical" else "x"


@dataclass(frozen=True)
class Relation:
    decisions: Tuple[str, ...]
    #: decision -> (field of RelationEffects, value)
    effect: Callable[[str], Tuple[str, object]]
    #: Used when the library does not state the relation at all. ``None``
    #: means the relation is required.
    default: object = None
    summary: str = ""


RELATIONS: Dict[str, Relation] = {
    "mirror_pairs": Relation(
        decisions=("enforce", "off"),
        effect=lambda d: ("enforce_mirror_pairs", d == "enforce"),
        summary="mirror-pair blocks built by reflection and constrained about one axis"),
    "mirror_axis": Relation(
        decisions=("parallel", "perpendicular", "free"),
        effect=lambda d: ("axis_rule", d),
        summary="symmetry-axis candidates relative to the gate lines"),
    "centre_fixed_devices": Relation(
        decisions=("hard", "soft", "soft_all", "off"),
        effect=lambda d: ("centre_fixed_mode", d),
        # Libraries older than this registry may omit it; the flow then did
        # soft-centre, so the default keeps that behaviour.
        default="soft",
        summary="how fixed/self-symmetric devices are centred on the symmetry axis"),
    "uniform_gate_orientation": Relation(
        decisions=("enforce", "off"),
        effect=lambda d: ("keep_gates", d == "enforce"),
        default=False,
        summary="gate-bearing blocks keep their gate direction"),
    "edge_dummies": Relation(
        decisions=("enforce", "off"),
        effect=lambda d: ("enforce_edge_dummies", d == "enforce"),
        default=True,
        summary="electrically tied-off MOS dummies (S == D) sit on outer chain edges"),
    "contact_density": Relation(
        decisions=("learned", "full_capacity"),
        effect=lambda d: ("contact_density", d),
        default="learned",
        summary="diffusion contact rows: learned policy or full width capacity"),
    "isolate_subcircuits": Relation(
        decisions=("enforce", "off"),
        effect=lambda d: ("isolate_subcircuits", d == "enforce"),
        default=False,
        summary="do not merge diffusion chains or decoupling wells across distinct subcircuit instances"),
    "co_cell_stack": Relation(
        decisions=("enforce", "off"),
        effect=lambda d: ("co_cell_stack", d == "enforce"),
        default=False,
        summary="center- and aspect-align multi-plane blocks belonging to the same subcircuit instance"),
    "passive_orientation": Relation(
        decisions=("locked_with_gates", "free"),
        effect=lambda d: ("passive_orientation", d),
        default="locked_with_gates",
        summary="whether cap_var passive devices may rotate 90 degrees independently of MOS gates"),
    "mirror_pair_proximity": Relation(
        decisions=("off", "soft", "tight"),
        effect=lambda d: ("mirror_pair_proximity", d),
        default="off",
        summary="keep mirrored MOS pair blocks close across the symmetry axis"),
    "net_proximity": Relation(
        decisions=("off", "hpwl"),
        effect=lambda d: ("net_proximity", d),
        default="off",
        summary="minimise local signal-net HPWL and co-locate same-subcircuit blocks"),
    "diff_pair_pattern": Relation(
        decisions=("grouped", "interdigitated", "common_centroid"),
        effect=lambda d: ("diff_pair_pattern", d),
        default="grouped",
        summary="finger ordering for symmetric multi-finger differential pairs"),
    "passive_envelope": Relation(
        decisions=("off", "sandwich"),
        effect=lambda d: ("passive_envelope", d),
        default="off",
        summary="sandwich active MOS core between mirrored framing passive pairs"),
    "aspect_ratio": Relation(
        decisions=("off", "bounded"),
        effect=lambda d: ("aspect_ratio", d),
        default="off",
        summary="bound overall floorplan width/height aspect ratio within [min_ratio, max_ratio]"),
    "guard_ring": Relation(
        decisions=("off", "ptap_ring", "full"),
        effect=lambda d: ("guard_ring", d),
        default="off",
        summary="emit DRC-clean perimeter P-substrate guard ring and optional N-well ntap strips"),
    "routing_channel": Relation(
        decisions=("off", "reserve"),
        effect=lambda d: ("routing_channel", d),
        default="off",
        summary="reserve PDK-scaled metal1 track pitches between device blocks and passive corridors"),
    "cmos_row_stack": Relation(
        decisions=("off", "pmos_top", "nmos_top"),
        effect=lambda d: ("cmos_row_stack", d),
        default="off",
        summary="stratify PMOS and NMOS blocks into upper/lower horizontal bands and decouple MOS row-pairing from horizontal passive envelopes"),
    "signal_flow": Relation(
        decisions=("off", "left_to_right", "right_to_left", "bottom_to_top", "top_to_bottom"),
        effect=lambda d: ("signal_flow", d),
        default="off",
        summary="order active stages monotonically along signal flow inferred from SPICE port-to-port BFS topology"),
}

_FIELDS = {"enforce_mirror_pairs": "mirror_pairs", "axis_rule": "mirror_axis",
           "centre_fixed_mode": "centre_fixed_devices", "keep_gates": "uniform_gate_orientation",
           "enforce_edge_dummies": "edge_dummies", "contact_density": "contact_density",
           "isolate_subcircuits": "isolate_subcircuits", "co_cell_stack": "co_cell_stack",
           "passive_orientation": "passive_orientation",
           "mirror_pair_proximity": "mirror_pair_proximity",
           "net_proximity": "net_proximity",
           "diff_pair_pattern": "diff_pair_pattern",
           "passive_envelope": "passive_envelope",
           "aspect_ratio": "aspect_ratio",
           "guard_ring": "guard_ring",
           "routing_channel": "routing_channel",
           "cmos_row_stack": "cmos_row_stack",
           "signal_flow": "signal_flow"}


def relation_effects(library: Mapping[str, object]) -> RelationEffects:
    """Translate a library's relations into their effects, by the registry."""
    stated = library["relations"]
    unknown = sorted(set(stated) - set(RELATIONS))
    if unknown:
        raise ValueError(f"library relations {unknown} have no entry in the relation "
                         "registry (clay/learning/relations.py); register what they do first")
    values: Dict[str, object] = {}
    for field_name, key in _FIELDS.items():
        relation = RELATIONS[key]
        if key not in stated:
            if relation.default is None:
                raise ValueError(f"library does not state required relation {key!r}")
            values[field_name] = relation.default
            continue
        entry = stated[key]
        decision = entry["decision"]
        if decision not in relation.decisions:
            raise ValueError(f"relation {key!r}: decision {decision!r} not in "
                             f"{relation.decisions}")
        name, value = relation.effect(decision)
        values[name] = value

    # Optional parameterised knobs on registered intents (zero hardcoded PDK/circuit coords).
    cd = stated.get("contact_density", {})
    if "fill_fraction" in cd:
        f = float(cd["fill_fraction"])
        if not (0.0 < f <= 1.0):
            raise ValueError(f"contact_density.fill_fraction must lie in (0, 1]; got {f!r}")
        values["contact_fill_fraction"] = f
    mp = stated.get("mirror_pair_proximity", {})
    if "margin_active_spaces" in mp:
        mf = float(mp["margin_active_spaces"])
        if mf < 0.0:
            raise ValueError(f"mirror_pair_proximity.margin_active_spaces must be >= 0; got {mf!r}")
        values["proximity_margin_active_spaces"] = mf
    np_cfg = stated.get("net_proximity", {})
    if "max_net_fanout" in np_cfg:
        fan = int(np_cfg["max_net_fanout"])
        if fan < 2:
            raise ValueError(f"net_proximity.max_net_fanout must be >= 2; got {fan!r}")
        values["net_proximity_max_fanout"] = fan
    if "weight" in np_cfg:
        w = int(np_cfg["weight"])
        if w < 0:
            raise ValueError(f"net_proximity.weight must be >= 0; got {w!r}")
        values["net_proximity_weight"] = w
    if "subcircuit_weight" in np_cfg:
        sw = int(np_cfg["subcircuit_weight"])
        if sw < 0:
            raise ValueError(f"net_proximity.subcircuit_weight must be >= 0; got {sw!r}")
        values["subcircuit_colocation_weight"] = sw
    pe_cfg = stated.get("passive_envelope", {})
    if "overhang_ratio" in pe_cfg:
        ov = float(pe_cfg["overhang_ratio"])
        if ov < 0.0:
            raise ValueError(f"passive_envelope.overhang_ratio must be >= 0; got {ov!r}")
        values["passive_overhang_ratio"] = ov
    ar_cfg = stated.get("aspect_ratio", {})
    if "min_ratio" in ar_cfg:
        ar_lo = float(ar_cfg["min_ratio"])
        if ar_lo <= 0.0:
            raise ValueError(f"aspect_ratio.min_ratio must be > 0; got {ar_lo!r}")
        values["aspect_min_ratio"] = ar_lo
    if "max_ratio" in ar_cfg:
        ar_hi = float(ar_cfg["max_ratio"])
        if ar_hi <= 0.0:
            raise ValueError(f"aspect_ratio.max_ratio must be > 0; got {ar_hi!r}")
        values["aspect_max_ratio"] = ar_hi
    if values.get("aspect_min_ratio", 0.5) > values.get("aspect_max_ratio", 2.0):
        raise ValueError("aspect_ratio.min_ratio must be <= aspect_ratio.max_ratio")
    gr_cfg = stated.get("guard_ring", {})
    if "margin_factor" in gr_cfg:
        mf = float(gr_cfg["margin_factor"])
        if mf < 1.0:
            raise ValueError(f"guard_ring.margin_factor must be >= 1.0; got {mf!r}")
        values["guard_ring_margin_factor"] = mf
    if "contact_pitch_factor" in gr_cfg:
        pf = float(gr_cfg["contact_pitch_factor"])
        if pf < 1.0:
            raise ValueError(f"guard_ring.contact_pitch_factor must be >= 1.0; got {pf!r}")
        values["guard_ring_contact_pitch_factor"] = pf
    rc_cfg = stated.get("routing_channel", {})
    if "tracks" in rc_cfg:
        tr = float(rc_cfg["tracks"])
        if tr < 0.0:
            raise ValueError(f"routing_channel.tracks must be >= 0.0; got {tr!r}")
        values["routing_channel_tracks"] = tr
    if "passive_gap_tracks" in rc_cfg:
        pg = float(rc_cfg["passive_gap_tracks"])
        if pg < 0.0:
            raise ValueError(f"routing_channel.passive_gap_tracks must be >= 0.0; got {pg!r}")
        values["routing_passive_gap_tracks"] = pg
    cr_cfg = stated.get("cmos_row_stack", {})
    if "row_gap_tracks" in cr_cfg:
        rg = float(cr_cfg["row_gap_tracks"])
        if rg < 0.0:
            raise ValueError(f"cmos_row_stack.row_gap_tracks must be >= 0.0; got {rg!r}")
        values["cmos_row_gap_tracks"] = rg
    sf_cfg = stated.get("signal_flow", {})
    if "weight" in sf_cfg:
        sw = int(sf_cfg["weight"])
        if sw < 0:
            raise ValueError(f"signal_flow.weight must be >= 0; got {sw!r}")
        values["signal_flow_weight"] = sw
    if "hard_gap" in sf_cfg:
        hg = int(sf_cfg["hard_gap"])
        if hg < 0:
            raise ValueError(f"signal_flow.hard_gap must be >= 0; got {hg!r}")
        values["signal_flow_hard_gap"] = hg

    return RelationEffects(**values)


__all__ = ["RELATIONS", "Relation", "RelationEffects", "relation_effects"]
