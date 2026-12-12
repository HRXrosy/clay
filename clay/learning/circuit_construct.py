"""Primitives split out of ``circuit_generate.assemble`` (design doc §5, step S3).

``assemble`` used to hold circuit knowledge in one function: which constructor
serves which device class, how a diffusion chain becomes a contacted row (with
a varactor special case), which blocks are mirror pairs or centred, and the
call into the placement solver. Each of those is now a classified primitive:

* :func:`build_chain_row` - one diffusion chain -> contacted row. How a device
  class other than plain MOS is drawn (the SKY130 varactor: n+ tap in an
  n-well, varactor cut rules) is read from ``Pack.chain_construction``.
* :func:`placement_units` - chains and the remaining devices -> the units to
  place, in build order, with their mirror relations.
* :func:`placement_intents` - units -> mirror pairs, hard and soft centring.
* :func:`place_blocks` - block spaces + intents -> placement (calls
  ``solve_blocks`` with the pack's well rules).

Which constructor builds which unit is not named here or in ``assemble``: it is
the classification's ``dispatch`` entry for the unit's device class.
"""
from __future__ import annotations

from collections import namedtuple
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from clay.layout.synth.area_placement import solve_blocks
from clay.learning.action_space import solver_blocks, ties
from clay.learning.contact_primitives import build_row, contact_plan_from_policy
from clay.learning.diffusion_chains import subcircuit_scope

_Dev = namedtuple("_Dev", "name model w_nm l_nm")


def build_chain_row(chain, policy, *, pack):
    """Construct one diffusion chain with the learned contact policy.

    A device class listed in ``pack.chain_construction`` is drawn on that
    diffusion role with those rule replacements (each applied only where the
    pack defines the replacement key); any other class is a plain MOS chain.
    """
    cls, kind, model, l_nm, w_nm, well = chain.group
    profile = pack.chain_construction.get(cls, {})
    over = {k: v for k, v in profile.get("rule_overrides", {}).items() if pack.has(v)} \
        if "rule_overrides" in profile else None
    plan = contact_plan_from_policy(policy, w_nm, pack=pack, rule_overrides=over)
    devs = [_Dev(f"{f.device}#{f.index}", model, w_nm, l_nm) for f in chain.fingers]
    row = build_row(devs, None, plan, None, None, None, pack=pack,
                    gate_nets=list(chain.gate_nets), segment_nets=list(chain.segment_nets),
                    kind=kind, diffusion_role=profile.get("diffusion_role", "active"),
                    well=well is not None, rule_overrides=over,
                    finger_names=[f.device for f in chain.fingers])
    row["well_domain"] = well
    return row


def build_learned_pattern_row(chain, library, *, pack):
    """Alternative MOS chain constructor: the inverter-trained construction.

    Step S5 (design doc §6.3): the inverter flow's learned construction - a
    diffusion pattern of ``rail``/``output`` segments per gate count, and a
    contact policy per polarity, both fitted on inverter layouts - offered to
    the coordinator as an *alternative* to ``build_chain_row`` for ``mos``
    chains. It applies to any chain whose channels share one gate net and
    whose segment nets bind consistently to the learned pattern's symbols;
    any other chain is refused (the candidate using it is then rejected).

    ``library`` is an inverter contact library (``clay.contact-primitive``
    v1/v2), the same one the inverter flow uses.
    """
    from clay.learning.contact_primitives import contact_plan
    cls, kind, model, l_nm, w_nm, well = chain.group
    if cls != "mos":
        raise ValueError(f"learned pattern construction is for MOS chains, not {cls!r}")
    gates = set(chain.gate_nets)
    if len(gates) != 1:
        raise ValueError(f"chain {chain.name}: learned pattern needs one gate net, "
                         f"has {sorted(gates)}")
    k = len(chain.fingers)
    patterns = [pt for pt in library["patterns"].get(kind, []) if pt["gate_count"] == k]
    if not patterns:
        raise ValueError(f"chain {chain.name}: no learned {kind} pattern for {k} gates")
    segments = list(patterns[0]["segments"])
    binding = {}
    for symbol, net in zip(segments, chain.segment_nets):
        if binding.setdefault(symbol, net) != net:
            raise ValueError(f"chain {chain.name}: segment nets do not follow the learned "
                             f"pattern {segments}")
    if set(binding) != {"rail", "output"} or binding["rail"] == binding["output"]:
        raise ValueError(f"chain {chain.name}: segment nets do not follow the learned "
                         f"pattern {segments}")
    plan = contact_plan(library, kind, w_nm, pack=pack)
    devs = [_Dev(f"{f.device}#{f.index}", model, w_nm, l_nm) for f in chain.fingers]
    row = build_row(devs, segments, plan, chain.gate_nets[0], binding["output"],
                    binding["rail"], None, pack=pack, gate_nets=list(chain.gate_nets),
                    segment_nets=list(chain.segment_nets), kind=kind,
                    well=well is not None, finger_names=[f.device for f in chain.fingers])
    row["well_domain"] = well
    return row


@dataclass(frozen=True)
class Unit:
    """One thing to place: a diffusion chain or a device built on its own.

    ``kind`` is the classification type of ``payload`` (``Chain`` or
    ``Device``), which is how a constructor is matched to it. A unit with
    ``mirror_of`` is not constructed: it is the reflection of that unit.
    ``order`` fixes the order in which placement intents are stated.
    """
    name: str
    cls: str
    kind: str
    payload: Any
    mirror_of: Optional[str]
    self_symmetric: bool
    paired: bool
    well: Optional[str]
    sources: Tuple[str, ...]
    order: float


def _unit_well(cls: str, well: Optional[str], sources: Sequence[str], *, isolate_subcircuits: bool) -> Optional[str]:
    if well is None or not isolate_subcircuits or cls != "cap_var":
        return well
    scopes = {subcircuit_scope(s) for s in sources}
    if len(scopes) == 1:
        sc = next(iter(scopes))
        if sc:
            return f"{well}@{sc}"
    return well


def placement_units(chains, circuit, symmetry=None, *, chain_classes,
                    isolate_subcircuits: bool = False) -> Tuple[Unit, ...]:
    """Units in build order: chains, then their mirror chains, then every
    device whose class is not built as a chain, each followed by its mirror
    mate. ``symmetry`` is the netlist symmetry the construction enforces
    (``None`` when mirror pairs are off)."""
    units: List[Unit] = []
    for i, ch in enumerate(chains):
        if ch.mirror_of:
            continue
        devices = tuple(sorted({f.device for f in ch.fingers}))
        paired = symmetry is not None and any(symmetry.mate(d) != d for d in devices)
        well = _unit_well(ch.group[0], ch.group[5], devices, isolate_subcircuits=isolate_subcircuits)
        units.append(Unit(ch.name, ch.group[0], "Chain", ch, None, ch.self_symmetric, paired,
                          well, devices, float(i)))
    for i, ch in enumerate(chains):
        if ch.mirror_of:
            devices = tuple(sorted({f.device for f in ch.fingers}))
            well = _unit_well(ch.group[0], ch.group[5], devices, isolate_subcircuits=isolate_subcircuits)
            units.append(Unit(ch.name, ch.group[0], "Chain", ch, ch.mirror_of, ch.self_symmetric,
                              True, well, devices, float(i)))
    built = {u.name for u in units}
    k = len(chains)
    for d in circuit.devices:
        if d.cls in chain_classes:
            continue
        mate = symmetry.mate(d.name) if symmetry is not None else d.name
        if mate != d.name and mate in built:
            continue                       # built as the mirror half of its mate
        units.append(Unit(d.name, d.cls, "Device", d, None, False, mate != d.name, None,
                          (d.name,), float(k)))
        built.add(d.name)
        if mate != d.name:
            units.append(Unit(mate, d.cls, "Device", None, d.name, False, True, None,
                              (mate,), k + 0.5))
            built.add(mate)
        k += 1
    return tuple(units)


@dataclass(frozen=True)
class PlacementIntents:
    """What the placement must honour about the symmetry axis, plus data for
    any other registered constraint kind (``extra``: kind -> data; see
    :mod:`clay.layout.synth.placement_constraints`, step S3b)."""
    pairs: List[Tuple[str, str]]
    centred: List[str]
    soft: List[str]
    extra: Mapping[str, Any] = field(default_factory=dict)
    routing_halo_nm: int = 0


def _unit_nets(unit: Unit, circuit) -> frozenset:
    """Signal/terminal nets touched by ``unit`` (pure netlist connectivity)."""
    if unit.kind == "Chain" and unit.payload is not None:
        return frozenset(unit.payload.gate_nets) | frozenset(unit.payload.segment_nets)
    if circuit is not None:
        devs = {d.name: d for d in circuit.devices}
        out = set()
        for src in unit.sources:
            if src in devs:
                out.update(devs[src].nets.values())
        return frozenset(out)
    return frozenset()


def _signal_flow_ranks(units: Sequence[Unit], circuit) -> Dict[str, int]:
    """Infer topological signal-flow stage ranks purely from SPICE port/pin
    connectivity (zero hardcoded net/device names).

    Primary inputs are circuit ports that drive MOS gates and are neither S/D
    nor bulk rails. BFS propagates from each active (non-dummy) MOS gate to
    its non-rail S/D terminals. Returns ``{}`` when fewer than two distinct
    ranks exist (graceful no-op on symmetric loops or single-stage circuits).
    """
    if circuit is None or not getattr(circuit, "ports", ()):
        return {}
    gate_nets = set()
    sd_nets = set()
    bulk_nets = set()
    for d in circuit.devices:
        if d.cls == "mos":
            gate_nets.add(d.net("g"))
            sd_nets.add(d.net("s"))
            sd_nets.add(d.net("d"))
            bulk_nets.add(d.net("b"))
    primary_inputs = sorted(
        p for p in circuit.ports
        if p in gate_nets and p not in sd_nets and p not in bulk_nets
    )
    if not primary_inputs:
        return {}
    gate_to_out: Dict[str, set] = defaultdict(set)
    for d in circuit.devices:
        if d.cls != "mos" or d.net("s") == d.net("d"):
            continue
        g = d.net("g")
        for term in ("s", "d"):
            sn = d.net(term)
            if sn not in bulk_nets and sn != g:
                gate_to_out[g].add(sn)
    net_rank: Dict[str, int] = {n: 0 for n in primary_inputs}
    q = deque(primary_inputs)
    while q:
        n = q.popleft()
        r = net_rank[n]
        for nxt in sorted(gate_to_out.get(n, ())):
            if nxt not in net_rank:
                net_rank[nxt] = r + 1
                q.append(nxt)
    devs = {d.name: d for d in circuit.devices}
    unit_ranks: Dict[str, int] = {}
    for u in units:
        if u.cls != "mos":
            continue
        ranks = [
            net_rank[devs[src].net("g")]
            for src in u.sources
            if src in devs and devs[src].cls == "mos"
            and devs[src].net("s") != devs[src].net("d")
            and devs[src].net("g") in net_rank
        ]
        if ranks:
            unit_ranks[u.name] = min(ranks)
    if len(set(unit_ranks.values())) < 2:
        return {}
    return unit_ranks


def placement_intents(units: Sequence[Unit], symmetry=None, *, axis=None,
                      soft_centre=True, centre_fixed_mode: Optional[str] = None,
                      co_cell_stack: bool = False,
                      mirror_pair_proximity: str = "off",
                      proximity_margin_active_spaces: float = 4.0,
                      net_proximity: str = "off",
                      net_proximity_max_fanout: int = 6,
                      net_proximity_weight: int = 1,
                      subcircuit_colocation_weight: int = 2,
                      passive_envelope: str = "off",
                      passive_overhang_ratio: float = 0.15,
                      aspect_ratio: str = "off",
                      aspect_min_ratio: float = 0.5,
                      aspect_max_ratio: float = 2.0,
                      routing_channel: str = "off",
                      routing_channel_tracks: float = 1.0,
                      routing_passive_gap_tracks: float = 2.0,
                      cmos_row_stack: str = "off",
                      cmos_row_gap_tracks: float = 0.0,
                      signal_flow: str = "off",
                      signal_flow_weight: int = 2,
                      signal_flow_hard_gap: int = 2,
                      circuit=None, spaces=None, pack=None) -> PlacementIntents:
    """Mirror pairs, hard-centred and soft-centred units about ``axis``, plus
    optional co-cell multi-plane stacking (I13), mirror-pair proximity (I7),
    netlist-connectivity HPWL + subcircuit co-location (I11), passive envelope
    sandwiching & aspect-ratio bounds (I14), and fixed-device centring modes (I4).

    Zero hardcoded coordinates, zero hardcoded net/device names, and all
    margins/weights are explicit parameters.
    """
    pairs: List[Tuple[str, str]] = []
    centred: List[str] = []
    soft: List[str] = []
    extra: Dict[str, Any] = {}
    by_name = {u.name: u for u in units}
    ordered = sorted(units, key=lambda u: u.order)
    mode = centre_fixed_mode if centre_fixed_mode is not None else ("soft" if soft_centre else "off")
    if symmetry is not None and axis is not None:
        for u in ordered:
            if u.mirror_of:
                pairs.append((u.mirror_of, u.name))
            elif u.self_symmetric and u.paired:
                if mode in ("hard", "soft"):
                    centred.append(u.name)
                elif mode == "soft_all":
                    soft.append(u.name)
            elif not u.paired:
                if mode == "hard":
                    centred.append(u.name)
                elif mode in ("soft", "soft_all"):
                    soft.append(u.name)

    by_scope: Dict[str, List[Unit]] = {}
    for u in ordered:
        scopes = {subcircuit_scope(s) for s in u.sources}
        if len(scopes) == 1:
            sc = next(iter(scopes))
            if sc:
                by_scope.setdefault(sc, []).append(u)

    if co_cell_stack and spaces is not None:
        align_pairs: List[Tuple[str, str]] = []
        for sc in sorted(by_scope):
            members = by_scope[sc]
            planes = {spaces[u.name].variants[0].block.plane for u in members}
            if len(planes) < 2:
                continue
            dev_units = [u for u in members if spaces[u.name].variants[0].block.plane == "device"]
            other_units = [u for u in members if spaces[u.name].variants[0].block.plane != "device"]
            if len(dev_units) == 1:
                anchor = dev_units[0].name
                for o in other_units:
                    align_pairs.append((anchor, o.name))
        if align_pairs:
            extra["co_cell_align"] = align_pairs
            extra["co_cell_aspect"] = list(align_pairs)

    if mirror_pair_proximity in ("soft", "tight") and pairs:
        mos_pairs = [
            (a, b) for a, b in pairs
            if by_name[a].cls == "mos" and by_name[b].cls == "mos"
        ]
        if mos_pairs:
            extra["pair_proximity"] = mos_pairs
            if mirror_pair_proximity == "tight" and spaces is not None and pack is not None:
                along = 0 if axis == "vertical" else 1
                margin = int(round(float(proximity_margin_active_spaces) * pack.nm("active_space")))
                limits = []
                for a, b in mos_pairs:
                    blk_a = spaces[a].variants[0].block
                    span = max(
                        (v.block.outer[along + 2] - v.block.outer[along])
                        for v in spaces[a].variants
                    )
                    max_dist = span + 2 * blk_a.halo + margin
                    limits.append((a, b, max_dist))
                extra["max_separation"] = limits

    if net_proximity == "hpwl":
        net_to_units: Dict[str, List[str]] = {}
        for u in ordered:
            for net in sorted(_unit_nets(u, circuit)):
                net_to_units.setdefault(net, []).append(u.name)
        hpwl_groups: List[Tuple[Tuple[str, ...], int]] = []
        if net_proximity_weight > 0:
            for net in sorted(net_to_units):
                members = tuple(dict.fromkeys(net_to_units[net]))
                if 2 <= len(members) <= net_proximity_max_fanout:
                    hpwl_groups.append((members, int(net_proximity_weight)))
        if subcircuit_colocation_weight > 0:
            for sc in sorted(by_scope):
                # Co-locate blocks belonging to the same leaf subcircuit instance
                # (e.g. NMOS + PMOS of an inverter, NOR gate, or buffer).
                dev_members = tuple(
                    u.name for u in by_scope[sc]
                    if spaces is None or spaces[u.name].variants[0].block.plane == "device"
                )
                if 2 <= len(dev_members) <= net_proximity_max_fanout:
                    hpwl_groups.append((dev_members, int(subcircuit_colocation_weight)))
        if hpwl_groups:
            extra["net_hpwl"] = hpwl_groups

    routing_halo_nm = 0
    passive_corridor_nm = 0
    if routing_channel == "reserve" and pack is not None:
        g = pack.nm("grid")
        track_pitch = pack.nm("metal_width") + pack.nm("metal_space")
        if routing_channel_tracks > 0.0:
            raw_halo = int(round(0.5 * float(routing_channel_tracks) * track_pitch))
            routing_halo_nm = ((raw_halo + g - 1) // g) * g
        if routing_passive_gap_tracks > 0.0:
            raw_corr = int(round(float(routing_passive_gap_tracks) * track_pitch))
            passive_corridor_nm = ((raw_corr + g - 1) // g) * g

    # I17: CMOS polarity stratification (PMOS upper/lower band vs NMOS band)
    # with automatic coordination when axis == 'horizontal': same-polarity MOS
    # mirror pairs cannot straddle a horizontal axis AND sit in one polarity
    # row, so they are automatically promoted to horizontal row-aligned pairs
    # while framing passives keep their top/bottom mirror symmetry.
    if cmos_row_stack in ("pmos_top", "nmos_top"):
        pmos_names = tuple(u.name for u in ordered if u.cls == "mos" and u.well is not None)
        nmos_names = tuple(u.name for u in ordered if u.cls == "mos" and u.well is None)
        if pmos_names and nmos_names:
            row_gap_nm = 0
            if cmos_row_gap_tracks > 0.0 and pack is not None:
                g = pack.nm("grid")
                tp = pack.nm("metal_width") + pack.nm("metal_space")
                row_gap_nm = ((int(round(float(cmos_row_gap_tracks) * tp)) + g - 1) // g) * g
            upper = pmos_names if cmos_row_stack == "pmos_top" else nmos_names
            lower = nmos_names if cmos_row_stack == "pmos_top" else pmos_names
            extra["polarity_bands"] = (upper, lower, row_gap_nm)
            if axis == "horizontal":
                row_pairs: List[Tuple[str, str]] = []
                kept_pairs: List[Tuple[str, str]] = []
                for a, b in pairs:
                    if by_name[a].cls == "mos" and by_name[b].cls == "mos":
                        row_pairs.append((a, b))
                    else:
                        kept_pairs.append((a, b))
                pairs = kept_pairs
                if row_pairs:
                    extra["row_aligned_pairs"] = row_pairs
                # Horizontal axis belongs to framing passives; MOS blocks sit
                # in their polarity bands rather than on y == axis.
                centred = [n for n in centred if by_name[n].cls != "mos"]
                soft = [n for n in soft if by_name[n].cls != "mos"]

    if passive_envelope == "sandwich" and axis is not None and pairs and spaces is not None:
        mos_names = tuple(u.name for u in ordered if u.cls == "mos")
        if mos_names:
            trans = 1 if axis == "vertical" else 0
            max_mos_span = max(
                min(v.block.outer[trans + 2] - v.block.outer[trans] for v in spaces[m].variants)
                for m in mos_names
            )
            # Account for any hard-centred MOS blocks that must all sit on one line.
            centred_mos = [m for m in centred if m in by_name and by_name[m].cls == "mos"]
            hard_line_span = sum(
                min(v.block.outer[trans + 2] - v.block.outer[trans] for v in spaces[m].variants)
                + 2 * (spaces[m].variants[0].block.halo + routing_halo_nm)
                for m in centred_mos
            )
            if pack is not None and len({by_name[m].well is not None for m in centred_mos}) > 1:
                hard_line_span += pack.nm("well_to_opposite_active")
            req_span = max(max_mos_span, hard_line_span)
            # Pick one representative per co-cell passive pair (prefer device plane,
            # else largest transverse span) and ensure feasibility against req_span.
            seen_scopes = set()
            sandwich_specs = []
            for a, b in pairs:
                if by_name[a].cls == "mos" or by_name[b].cls == "mos":
                    continue
                sc_pair = (subcircuit_scope(by_name[a].sources[0]),
                           subcircuit_scope(by_name[b].sources[0]))
                if sc_pair != ("", "") and sc_pair in seen_scopes:
                    continue
                p_span = max(
                    v.block.outer[trans + 2] - v.block.outer[trans]
                    for v in spaces[a].variants
                )
                if p_span >= max_mos_span:
                    if sc_pair != ("", ""):
                        seen_scopes.add(sc_pair)
                    ov_nm = int(round(float(passive_overhang_ratio) * p_span))
                    if p_span + 2 * ov_nm < req_span:
                        ov_nm = (req_span - p_span + 1) // 2
                    sandwich_specs.append((a, b, mos_names, ov_nm, passive_corridor_nm))
            if sandwich_specs:
                extra["passive_sandwich"] = sandwich_specs

    if aspect_ratio == "bounded":
        extra["aspect_ratio"] = (float(aspect_min_ratio), float(aspect_max_ratio))

    # I18: Directed port-to-port topological signal-flow progression
    if signal_flow in ("left_to_right", "right_to_left", "bottom_to_top", "top_to_bottom"):
        unit_ranks = _signal_flow_ranks(ordered, circuit)
        if unit_ranks:
            coord_axis = 0 if signal_flow in ("left_to_right", "right_to_left") else 1
            direction = 1 if signal_flow in ("left_to_right", "bottom_to_top") else -1
            # Never emit hard ordering along the same coordinate as active
            # mirror pairs (prevents conflicts with vertical left-right mirror).
            mirror_on_same_axis = (
                (axis == "vertical" and coord_axis == 0)
                or (axis == "horizontal" and coord_axis == 1)
            )
            mirror_members = {n for p in pairs for n in p} if mirror_on_same_axis else set()
            ranked_names = sorted(unit_ranks, key=lambda n: (unit_ranks[n], by_name[n].order))
            hard_pairs: List[Tuple[str, str]] = []
            soft_pairs: List[Tuple[str, str]] = []
            for i, u_name in enumerate(ranked_names):
                ru = unit_ranks[u_name]
                for v_name in ranked_names[i + 1:]:
                    rv = unit_ranks[v_name]
                    diff = rv - ru
                    if diff <= 0:
                        continue
                    if (signal_flow_hard_gap > 0 and diff >= signal_flow_hard_gap
                            and u_name not in mirror_members and v_name not in mirror_members):
                        hard_pairs.append((u_name, v_name))
                    elif diff == 1 or signal_flow_hard_gap == 0:
                        soft_pairs.append((u_name, v_name))
            if hard_pairs or soft_pairs:
                extra["signal_flow_order"] = (
                    coord_axis, direction, hard_pairs, soft_pairs, int(signal_flow_weight)
                )

    return PlacementIntents(pairs, centred, soft, extra=extra, routing_halo_nm=routing_halo_nm)


def place_blocks(spaces, intents, *, pack, axis=None, seconds, workers=8, hint=None,
                 variant_hint=None, canonical_seconds=None, defer_canonical=False,
                 pinned_area_nm2=None, soft_area_slack_pct: float = 0.0):
    """Orientation and position of every block, jointly, by ``solve_blocks``.

    ``defer_canonical`` / ``pinned_area_nm2``: two-stage placement for the
    construction search (design doc §6, plan A) - see ``solve_blocks``.
    """
    s_blocks = solver_blocks(spaces)
    if getattr(intents, "routing_halo_nm", 0) > 0:
        extra_h = int(intents.routing_halo_nm)
        for blk in s_blocks.values():
            if blk["plane"] == "device":
                blk["halo"] = int(blk["halo"]) + extra_h
    return solve_blocks(s_blocks, grid=pack.nm("grid"),
                        well_to_opposite=pack.nm("well_to_opposite_active"),
                        well_space=pack.nm("well_space"), axis=axis,
                        pairs=intents.pairs, centred=intents.centred,
                        soft_centred=intents.soft, seconds=seconds, workers=workers,
                        hint=hint, ties=ties(spaces), variant_hint=variant_hint,
                        canonical_seconds=canonical_seconds,
                        constraints=dict(intents.extra) or None,
                        defer_canonical=defer_canonical, pinned_area_nm2=pinned_area_nm2,
                        soft_area_slack_pct=soft_area_slack_pct)


def verification_feedback(record, *, orientation_search=True):
    """What to do when a solved construction candidate fails a layout check.

    A ``decide`` primitive with ``decision_role: feedback`` (design doc §6.5):
    it returns the decision as data and does nothing itself; the search loop
    carries it out. Today one rule: the placement model does not see
    marker-layer interactions (materialize's implant/npc closing can leave
    slivers once neighbours are turned), so an oriented optimum that fails a
    check is retried with the fixed orientation the flow used before. The
    retry yields a valid layout, not a proof: the candidate stays open unless
    its (oriented, still sound) bound settles it.
    """
    if record.get("kind") == "solved" and not record.get("verified") and orientation_search:
        return {"action": "retry_fixed_orientation",
                "reason": "oriented optimum failed a layout check: "
                          + ", ".join(record["result"]["verification"]["failed"])}
    return {"action": "none", "reason": ""}


__all__ = ["build_chain_row", "build_learned_pattern_row", "Unit", "placement_units",
           "PlacementIntents", "placement_intents", "place_blocks", "verification_feedback"]
