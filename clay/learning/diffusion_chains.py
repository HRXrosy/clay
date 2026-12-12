"""Finger folding and diffusion-sharing chains for arbitrary MOS netlists.

This is the general replacement for the inverter's "one NMOS row + one PMOS
row" assumption. Two operations, both stated on nets only:

``fold_devices``
    Split each MOS/varactor into fingers: the netlist's own ``nf * m``, times
    an optional extra fold factor that brings each finger under a target
    width. Folding never changes total W or L; it is a layout freedom the
    decision step chooses, not a learned imitation.

``diffusion_chains``
    Order fingers of one *compatible group* (same diffusion class, model, L,
    finger W and well domain) into chains where neighbouring channels share a
    diffusion segment. Sharing is admitted only where the shared terminals are
    on the same net -- the paper's condition (3), ``v(t_a) = v(t_b)``. Each
    group is decomposed into the fewest trails of its net multigraph (an Euler
    decomposition). When a netlist symmetry ``sigma`` is supplied, chains are
    built so that ``sigma`` maps the chain set onto itself: a component and its
    mirror component get mirror-image chains, and a sigma-invariant component
    gets one palindromic chain where the trail structure allows it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA = "clay.diffusion-chains.v1"


@dataclass(frozen=True)
class Finger:
    device: str
    index: int
    cls: str
    kind: str
    model: str
    l_nm: int
    w_nm: int
    gate: str
    source: str
    drain: str
    well: Optional[str]          # net of the n-well this diffusion sits in, else None

    @property
    def key(self) -> Tuple[str, int]:
        return (self.device, self.index)

    @property
    def group(self) -> Tuple:
        return (self.cls, self.kind, self.model, self.l_nm, self.w_nm, self.well)


def is_dummy_finger(f: Finger) -> bool:
    """True for an electrically tied-off MOS finger (``source == drain``).

    A conducting MOS switch or amplifier always bridges two distinct nets; a
    MOS finger with shorted source and drain carries zero DC channel current
    and acts as a dummy/edge-shield device. Varactors (``cls == 'cap_var'``)
    are excluded because both diffusion sides tie to the body net by definition.
    """
    return f.cls == "mos" and f.source == f.drain


def subcircuit_scope(device_name: str) -> str:
    """Hierarchical parent subcircuit instance path of a flattened device name.

    Returns ``""`` for top-level / flat devices without ``/``.
    """
    return device_name.rsplit("/", 1)[0] if "/" in device_name else ""


@dataclass(frozen=True)
class Chain:
    name: str
    group: Tuple
    fingers: Tuple[Finger, ...]
    segment_nets: Tuple[str, ...]
    gate_nets: Tuple[str, ...]
    mirror_of: Optional[str] = None      # name of the chain this one mirrors
    self_symmetric: bool = False

    @property
    def size(self) -> int:
        return len(self.fingers)

    def as_dict(self) -> Dict[str, object]:
        return {"name": self.name, "cls": self.group[0], "kind": self.group[1],
                "model": self.group[2], "l_nm": self.group[3], "w_nm": self.group[4],
                "well": self.group[5], "fingers": [f"{f.device}#{f.index}" for f in self.fingers],
                "segment_nets": list(self.segment_nets), "gate_nets": list(self.gate_nets),
                "mirror_of": self.mirror_of, "self_symmetric": self.self_symmetric}


def fold_factor(device, target_nm: Optional[int], *, pack) -> int:
    """Smallest extra fold ``k`` putting each finger at or under ``target_nm``.

    A fold is admissible only if the finger width stays on grid and at or
    above the diffusion minimum (``width_min``; ``var_min_width`` for a
    varactor). With no admissible fold under the target the largest admissible
    fold below it is used, and with none at all the device keeps its own nf.
    """
    base = device.nf * device.m
    if target_nm is None:
        return 1
    grid = pack.nm("grid")
    minimum = pack.nm("var_min_width") if device.cls == "cap_var" and pack.has("var_min_width") \
        else pack.nm("width_min")
    # A finger must also hold one contacted S/D column.
    enclosure = pack.nm("tap_cut_enclosure") if device.cls == "cap_var" and \
        pack.has("tap_cut_enclosure") else pack.nm("cut_to_active")
    minimum = max(minimum, pack.nm("cut") + 2 * enclosure)
    finger = device.w_nm // device.nf
    best = 1
    k = 1
    while finger // k >= minimum:
        if finger % k == 0 and (finger // k) % grid == 0:
            best = k
            if finger // k <= target_nm:
                return k
        k += 1
    del base
    return best


def fold_devices(circuit, target_nm: Optional[int] = None, *, pack,
                 targets: Optional[Mapping[str, int]] = None) -> Tuple[Finger, ...]:
    """Fingers of every diffusion device; ``targets`` may set a per-device target."""
    out: List[Finger] = []
    for d in circuit.devices:
        if d.cls not in ("mos", "cap_var"):
            continue
        tgt = targets.get(d.name, target_nm) if targets else target_nm
        k = fold_factor(d, tgt, pack=pack)
        n = d.nf * d.m * k
        if d.w_nm % (d.nf * k):
            raise ValueError(f"{d.name}: W={d.w_nm} does not split into {d.nf * k} fingers")
        fw = d.w_nm // (d.nf * k)
        if d.cls == "mos":
            gate, s, dr = d.net("g"), d.net("s"), d.net("d")
            well = d.net("b") if d.kind == "pmos" else None
        else:                                # varactor: gate = top, both sides = bot
            gate, s, dr = d.net("top"), d.net("bot"), d.net("bot")
            well = d.net("bot")
        for i in range(n):
            # Alternate S/D so a multi-finger device chains as s d s d ... by itself.
            a, b = (s, dr) if i % 2 == 0 else (dr, s)
            out.append(Finger(d.name, i, d.cls, d.kind, d.model, d.l_nm, fw, gate, a, b, well))
    return tuple(out)


# --------------------------------------------------------------------------
# trails
# --------------------------------------------------------------------------

def _trails(fingers: Sequence[Finger], start_pref: Optional[Sequence[str]] = None) -> List[List[Tuple[Finger, str, str]]]:
    """Minimum trail decomposition of a connected finger multigraph.

    Returns trails as lists of ``(finger, from_net, to_net)``. Odd-degree nets
    are paired by virtual edges, one Euler circuit/trail is walked, and the
    walk is cut at the virtual edges: ``max(1, odd/2)`` trails, the minimum.
    Deterministic: edges are visited in input order.
    """
    adj: Dict[str, List[int]] = {}
    edges: List[Tuple[Optional[Finger], str, str]] = []
    for f in fingers:
        edges.append((f, f.source, f.drain))
    for i, (_, a, b) in enumerate(edges):
        adj.setdefault(a, []).append(i)
        adj.setdefault(b, []).append(i)
    odd = [n for n, es in adj.items() if len(es) % 2]
    virtual = set()
    for a, b in zip(odd[1::2], odd[2::2]):
        i = len(edges)
        edges.append((None, a, b))
        adj[a].append(i)
        adj[b].append(i)
        virtual.add(i)
    if odd:
        start = odd[0]
    elif start_pref:
        start = next((n for n in start_pref if n in adj), next(iter(adj)))
    else:
        start = next(iter(adj))
    used = [False] * len(edges)
    ptr = {n: 0 for n in adj}
    stack: List[Tuple[str, Optional[int]]] = [(start, None)]
    circuit: List[Tuple[str, Optional[int]]] = []
    while stack:
        node, via = stack[-1]
        es = adj[node]
        while ptr[node] < len(es) and used[es[ptr[node]]]:
            ptr[node] += 1
        if ptr[node] == len(es):
            circuit.append(stack.pop())
        else:
            e = es[ptr[node]]
            used[e] = True
            _, a, b = edges[e]
            stack.append((b if a == node else a, e))
    circuit.reverse()
    walk: List[Tuple[int, str, str]] = []
    for (prev, _), (node, e) in zip(circuit, circuit[1:]):
        walk.append((e, prev, node))
    trails: List[List[Tuple[Finger, str, str]]] = [[]]
    for e, a, b in walk:
        if e in virtual:
            trails.append([])
        else:
            trails[-1].append((edges[e][0], a, b))
    # An Euler *circuit* cut at a virtual edge wraps around: join the tail onto the head.
    if odd and len(trails) > 1 and trails[0] and trails[-1] and trails[-1][-1][2] == trails[0][0][1]:
        trails[0] = trails[-1] + trails[0]
        trails.pop()
    return [t for t in trails if t]


def _components(fingers: Sequence[Finger]) -> List[List[Finger]]:
    parent: Dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for f in fingers:
        parent[find(f.source)] = find(f.drain)
    comps: Dict[str, List[Finger]] = {}
    for f in fingers:
        comps.setdefault(find(f.source), []).append(f)
    return list(comps.values())


def _split(trail, max_fingers: Optional[int]):
    if not max_fingers or len(trail) <= max_fingers:
        return [trail]
    n = -(-len(trail) // max_fingers)
    size = -(-len(trail) // n)
    return [trail[i:i + size] for i in range(0, len(trail), size)]


def _as_chain(name, trail, **kw) -> Chain:
    fingers = []
    for f, a, b in trail:
        # Orient the finger along the trail: its left terminal is ``a``.
        if (f.source, f.drain) != (a, b):
            f = Finger(f.device, f.index, f.cls, f.kind, f.model, f.l_nm, f.w_nm, f.gate, a, b, f.well)
        fingers.append(f)
    nets = [trail[0][1]] + [b for _, _, b in trail]
    return Chain(name, trail[0][0].group, tuple(fingers), tuple(nets),
                 tuple(f.gate for f in fingers), **kw)


def _map_finger(f: Finger, sym, by_key) -> Finger:
    return by_key[(sym.mate(f.device), f.index)]


def _mirror_trail(trail, sym, by_key):
    """sigma applied to a trail, walked in reverse (the mirror image)."""
    out = []
    for f, a, b in reversed(trail):
        g = _map_finger(f, sym, by_key)
        out.append((g, sym.net_map.get(b, b), sym.net_map.get(a, a)))
    return out


def _rotate_circuit_to(trail: List[Tuple[Finger, str, str]], preferred_nets: Sequence[str]) -> List[Tuple[Finger, str, str]]:
    """If ``trail`` is a closed Euler walk, cyclically rotate it to start/end at a preferred net."""
    if not trail or trail[0][1] != trail[-1][2] or not preferred_nets:
        return trail
    pref_set = set(preferred_nets)
    if trail[0][1] in pref_set:
        return trail
    for net in preferred_nets:
        for i, (_, a, _) in enumerate(trail):
            if a == net:
                return trail[i:] + trail[:i]
    return trail


def _attach_dummies_to_trails(
    trails: List[List[Tuple[Finger, str, str]]],
    dummies: Sequence[Finger],
) -> Tuple[List[List[Tuple[Finger, str, str]]], List[Finger]]:
    """Place ``S == D`` dummy fingers on the outer endpoints of active trails.

    Closed active trails are rotated so their outer endpoints land on nets with
    available dummies (preferring nets with >=2 dummies so both outer edges are
    shielded). Dummies are appended/prepended in balanced rounds across the two
    outer edges and are never inserted into a trail's interior.
    """
    if not dummies or not trails:
        return trails, list(dummies)
    pool: Dict[str, List[Finger]] = {}
    for d in dummies:
        pool.setdefault(d.source, []).append(d)

    out_trails: List[List[Tuple[Finger, str, str]]] = []
    for raw in trails:
        # Prefer nets with >=2 remaining dummies, then any net with >=1 dummy.
        pref = sorted(
            [n for n, ds in pool.items() if ds],
            key=lambda n: (-len(pool[n]), n),
        )
        t = list(_rotate_circuit_to(raw, pref))
        # Balanced outer-edge attachment rounds: left outer edge, then right outer edge.
        # Prefer a dummy whose gate net matches the adjacent finger's gate net to avoid
        # unnecessary gate-wire crossovers.
        while True:
            placed_any = False
            left_net = t[0][1]
            if pool.get(left_net):
                adj_gate = t[0][0].gate
                pick_i = next((i for i, d in enumerate(pool[left_net]) if d.gate == adj_gate), 0)
                d = pool[left_net].pop(pick_i)
                t.insert(0, (d, left_net, left_net))
                placed_any = True
            right_net = t[-1][2]
            if pool.get(right_net):
                adj_gate = t[-1][0].gate
                pick_i = next((i for i, d in enumerate(pool[right_net]) if d.gate == adj_gate), 0)
                d = pool[right_net].pop(pick_i)
                t.append((d, right_net, right_net))
                placed_any = True
            if not placed_any:
                break
        out_trails.append(t)

    leftover = [d for ds in pool.values() for d in ds]
    return out_trails, leftover


def _partition_symmetric(comp: Sequence[Finger], sym, by_key):
    """Split a sigma-invariant finger list into mirror-pair half + sigma-fixed fingers."""
    fixed_net = lambda n: sym.net_map.get(n, n) == n
    pairs, fixed = [], []
    seen = set()
    for f in comp:
        g = _map_finger(f, sym, by_key)
        if g.key == f.key:
            fixed.append(f)
        elif f.key not in seen:
            seen.update({f.key, g.key})
            pairs.append((f, g))
    side_a, side_b = set(), set()
    half = []
    for f, g in pairs:
        score_f = sum((n in side_a) - (n in side_b) for n in (f.source, f.drain) if not fixed_net(n))
        score_g = sum((n in side_a) - (n in side_b) for n in (g.source, g.drain) if not fixed_net(n))
        pick = f if score_f >= score_g else g
        half.append(pick)
        for n in (pick.source, pick.drain):
            if not fixed_net(n):
                side_a.add(n)
                side_b.add(sym.net_map.get(n, n))
    return half, fixed


def _apply_diff_pair_pattern(
    sym_trail: List[Tuple[Finger, str, str]],
    sym,
    pattern: str,
) -> List[Tuple[Finger, str, str]]:
    """Optionally reorder a pure 2-device symmetric multi-finger active trail
    (``A^k B^k`` with shared common-source net ``s`` and even ``k >= 4``) into
    ``interdigitated`` (``A2 B2 A2 B2 ...``, sigma-palindromic) or
    ``common_centroid`` (``A2 B2 ... B2 A2``, zero 1st-order centroid offset),
    preserving 100% legal diffusion sharing on every segment.
    """
    if pattern == "grouped" or len(sym_trail) < 8 or len(sym_trail) % 4 != 0:
        return sym_trail
    half_n = len(sym_trail) // 2
    left_half = sym_trail[:half_n]
    right_half = sym_trail[half_n:]
    left_devs = {f.device for f, _, _ in left_half}
    right_devs = {f.device for f, _, _ in right_half}
    if len(left_devs) != 1 or len(right_devs) != 1:
        return sym_trail
    dev_a = next(iter(left_devs))
    dev_b = next(iter(right_devs))
    if dev_a == dev_b or sym.mate(dev_a) != dev_b:
        return sym_trail
    # Every 2-finger dipole must start and end on the same shared common net.
    shared_net = sym_trail[0][1]
    if sym_trail[-1][2] != shared_net or left_half[-1][2] != shared_net:
        return sym_trail
    a_dipoles = [left_half[i:i + 2] for i in range(0, half_n, 2)]
    b_dipoles = [right_half[i:i + 2] for i in range(0, half_n, 2)]
    if any(d[0][1] != shared_net or d[-1][2] != shared_net for d in a_dipoles + b_dipoles):
        return sym_trail
    if pattern == "interdigitated":
        # A2 B2 A2 B2 ... (sigma-palindromic mirror symmetry + halved centroid offset)
        out: List[Tuple[Finger, str, str]] = []
        for da, db in zip(a_dipoles, b_dipoles):
            out.extend(da)
            out.extend(db)
        return out
    if pattern == "common_centroid":
        # A2 B2 ... | ... B2 A2 (exact 0 centroid offset across the array)
        k = len(a_dipoles)
        left_seq: List[Tuple[Finger, str, str]] = []
        right_seq: List[Tuple[Finger, str, str]] = []
        for idx in range(k):
            if idx % 2 == 0:
                left_seq.extend(a_dipoles[idx // 2])
                right_seq = list(a_dipoles[k - 1 - idx // 2]) + right_seq
            else:
                left_seq.extend(b_dipoles[idx // 2])
                right_seq = list(b_dipoles[k - 1 - idx // 2]) + right_seq
        # Ensure we use each dipole exactly once without duplication
        if len(a_dipoles) % 2 == 0:
            half_k = k // 2
            left_seq = []
            for j in range(half_k):
                left_seq.extend(a_dipoles[j])
                left_seq.extend(b_dipoles[j])
            right_seq = []
            for j in range(half_k - 1, -1, -1):
                right_seq.extend(b_dipoles[k - 1 - j])
                right_seq.extend(a_dipoles[k - 1 - j])
            return left_seq + right_seq
    return sym_trail


def _symmetric_edge_dummy_chains(comp, sym, by_key, *, diff_pair_pattern: str = "grouped"):
    """Build edge-dummy-shielded symmetric trail(s) for a sigma-invariant component.

    Returns either ``("self_symmetric", trail)``, ``("mirror_pair", half_trail)``,
    or ``None`` if the component cannot be formed as a single symmetric or
    mirrored edge-shielded construction.
    """
    fixed_net = lambda n: sym.net_map.get(n, n) == n
    actives = [f for f in comp if not is_dummy_finger(f)]
    dummies = [f for f in comp if is_dummy_finger(f)]
    if not actives or not dummies:
        return None

    half_act, fixed_act = _partition_symmetric(actives, sym, by_key)
    half_dum, fixed_dum = _partition_symmetric(dummies, sym, by_key)
    if fixed_dum:
        return None  # sigma-fixed dummy cannot sit on one outer edge without breaking symmetry

    # Align each dummy pair with half_act's non-fixed nets when possible.
    act_nonfixed = {n for f in half_act for n in (f.source, f.drain) if not fixed_net(n)}
    aligned_dum: List[Finger] = []
    for d in half_dum:
        m = _map_finger(d, sym, by_key)
        if d.source in act_nonfixed or fixed_net(d.source):
            aligned_dum.append(d)
        elif m.source in act_nonfixed:
            aligned_dum.append(m)
        else:
            aligned_dum.append(d)

    if not half_act or len(_components(half_act)) != 1:
        return None

    # Count dummies per net on half_act's side.
    dum_counts: Dict[str, int] = {}
    for d in aligned_dum:
        dum_counts[d.source] = dum_counts.get(d.source, 0) + 1

    # Case 1: If no fixed actives and half_act carries >=2 dummies on a non-fixed net,
    # merging into one palindromic chain would trap at least one dummy inside; keeping
    # a mirror pair of edge-shielded chains places every dummy on an outer edge.
    nonfixed_multi = [n for n, cnt in dum_counts.items() if cnt >= 2 and not fixed_net(n)]
    if not fixed_act and nonfixed_multi:
        half_trails = _trails(half_act, start_pref=nonfixed_multi)
        if len(half_trails) == 1:
            wrapped, leftover = _attach_dummies_to_trails(half_trails, aligned_dum)
            if not leftover:
                return ("mirror_pair", wrapped[0])

    # Case 2: Single self-symmetric palindromic active chain with mirror-paired dummies
    # placed on BOTH outer edges.
    pref_outer = sorted(dum_counts, key=lambda n: (-dum_counts[n], n))
    half_trails = _trails(half_act, start_pref=pref_outer)
    if len(half_trails) != 1:
        return None
    t = _rotate_circuit_to(half_trails[0], pref_outer)
    # The trail must end on a sigma-fixed net to meet its mirror image cleanly.
    if not fixed_net(t[-1][2]):
        if fixed_net(t[0][1]):
            t = [(f, b, a) for f, a, b in reversed(t)]
        else:
            return None
    elif t[0][1] not in dum_counts and t[-1][2] in dum_counts and fixed_net(t[0][1]):
        t = [(f, b, a) for f, a, b in reversed(t)]

    centre = t[-1][2]
    middle: List[Tuple[Finger, str, str]] = []
    if fixed_act:
        if any(not (fixed_net(f.source) and fixed_net(f.drain)) for f in fixed_act):
            return None
        ct = _trails(fixed_act, start_pref=[centre])
        if len(ct) != 1 or ct[0][0][1] != centre or ct[0][-1][2] != centre:
            return None
        middle = ct[0]

    sym_trail = t + middle + _mirror_trail(t, sym, by_key)
    sym_trail = _apply_diff_pair_pattern(sym_trail, sym, diff_pair_pattern)
    left_net = sym_trail[0][1]
    right_net = sym_trail[-1][2]
    left_gate = sym_trail[0][0].gate
    right_gate = sym_trail[-1][0].gate
    left_dums: List[Tuple[Finger, str, str]] = []
    right_dums: List[Tuple[Finger, str, str]] = []
    leftover_dums: List[Finger] = []
    for d in aligned_dum:
        m = _map_finger(d, sym, by_key)
        can_dm = d.source == left_net and m.source == right_net
        can_md = m.source == left_net and d.source == right_net
        if can_dm and can_md:
            # Both orientations legal on the endpoint nets: prefer matching adjacent gate net.
            score_dm = (d.gate == left_gate) + (m.gate == right_gate)
            score_md = (m.gate == left_gate) + (d.gate == right_gate)
            if score_md > score_dm:
                d, m = m, d
            left_dums.append((d, left_net, left_net))
            right_dums.insert(0, (m, right_net, right_net))
        elif can_dm:
            left_dums.append((d, left_net, left_net))
            right_dums.insert(0, (m, right_net, right_net))
        elif can_md:
            left_dums.append((m, left_net, left_net))
            right_dums.insert(0, (d, right_net, right_net))
        else:
            leftover_dums.append(d)
    if leftover_dums:
        return None
    return ("self_symmetric", left_dums + sym_trail + right_dums)


def _symmetric_trail(comp, sym, by_key):
    """One sigma-palindromic trail through a sigma-invariant component, or None.

    Pick one finger of every mirror pair (the half ``H``), walk an Euler trail
    of ``H`` that ends on a sigma-fixed net, then append its mirror image.
    sigma-fixed fingers are only admitted as a closed walk at that centre net.
    """
    fixed_net = lambda n: sym.net_map.get(n, n) == n
    half, fixed = _partition_symmetric(comp, sym, by_key)
    if not half:
        return None
    if len(_components(half)) != 1:
        return None
    trails = _trails(half)
    if len(trails) != 1:
        return None
    t = trails[0]
    # Make the trail end on a sigma-fixed net (reverse it if only the start is).
    if not fixed_net(t[-1][2]):
        if fixed_net(t[0][1]):
            t = [(f, b, a) for f, a, b in reversed(t)]
        else:
            return None
    centre = t[-1][2]
    middle = []
    if fixed:
        if any(not (fixed_net(f.source) and fixed_net(f.drain)) for f in fixed):
            return None
        ct = _trails(fixed, start_pref=[centre])
        if len(ct) != 1 or ct[0][0][1] != centre or ct[0][-1][2] != centre:
            return None
        middle = ct[0]
    return t + middle + _mirror_trail(t, sym, by_key)


def diffusion_chains(fingers: Sequence[Finger], symmetry=None, *,
                     max_fingers: Optional[int] = None, share: bool = True,
                     edge_dummies: bool = True,
                     isolate_subcircuits: bool = False,
                     diff_pair_pattern: str = "grouped") -> Tuple[Chain, ...]:
    """Chains covering every finger exactly once (see module docstring).

    ``share=False`` gives every device its own chain (fingers of one device
    still share their own S/D), which is the training layouts' style and the
    baseline the decision step compares against.

    ``edge_dummies=True`` (default): electrically tied-off MOS fingers
    (``source == drain``) are placed on the outer endpoints of compatible
    active diffusion chains rather than buried in the chain interior or split
    away as orphan single-finger islands.

    ``isolate_subcircuits=True``: respect SPICE ``.subckt`` instance boundaries
    so devices from distinct hierarchical instances never merge into one shared
    diffusion chain (symmetric subcircuit instances still emit mirror chain pairs).
    """
    by_key = {f.key: f for f in fingers}
    groups: Dict[Tuple, List[Finger]] = {}
    for f in fingers:
        gkey = (f.group, subcircuit_scope(f.device)) if isolate_subcircuits else f.group
        groups.setdefault(gkey, []).append(f)
    chains: List[Chain] = []
    names = count()
    done = set()

    def new_name():
        return f"c{next(names)}"

    def _emit_non_sym_trails(sub_fingers: Sequence[Finger]) -> List[List[Tuple[Finger, str, str]]]:
        if not edge_dummies:
            return _trails(sub_fingers)
        act = [f for f in sub_fingers if not is_dummy_finger(f)]
        dum = [f for f in sub_fingers if is_dummy_finger(f)]
        if not act or not dum:
            return _trails(sub_fingers)
        act_trails = [t for sc in _components(act) for t in _trails(sc)]
        wrapped, leftover = _attach_dummies_to_trails(act_trails, dum)
        if leftover:
            wrapped.extend(_trails(leftover))
        return wrapped

    for group in sorted(groups, key=str):
        members = groups[group]
        if share:
            comps = _components(members)
        else:
            per_dev: Dict[str, List[Finger]] = {}
            for f in members:
                per_dev.setdefault(f.device, []).append(f)
            comps = list(per_dev.values())
        comps.sort(key=lambda c: (min(f.key for f in c)))
        for comp in comps:
            keys = frozenset(f.key for f in comp)
            if keys & done:
                continue
            if symmetry is None:
                for trail in _emit_non_sym_trails(comp):
                    for piece in _split(trail, max_fingers):
                        chains.append(_as_chain(new_name(), piece))
                done |= keys
                continue
            mate_keys = frozenset((symmetry.mate(d), i) for d, i in keys)
            if mate_keys != keys:
                if not mate_keys <= set(by_key):
                    raise ValueError("symmetry maps a finger outside the netlist")
                for trail in _emit_non_sym_trails(comp):
                    for piece in _split(trail, max_fingers):
                        a = _as_chain(new_name(), piece)
                        b = _as_chain(new_name(), _mirror_trail(piece, symmetry, by_key),
                                      mirror_of=a.name)
                        chains.extend([a, b])
                done |= keys | mate_keys
                continue
            if edge_dummies:
                ed = _symmetric_edge_dummy_chains(
                    comp, symmetry, by_key, diff_pair_pattern=diff_pair_pattern
                )
                if ed is not None:
                    kind, trail = ed
                    if kind == "self_symmetric" and (not max_fingers or len(trail) <= max_fingers):
                        chains.append(_as_chain(new_name(), trail, self_symmetric=True))
                        done |= keys
                        continue
                    if kind == "mirror_pair" and (not max_fingers or len(trail) <= max_fingers):
                        a = _as_chain(new_name(), trail)
                        b = _as_chain(new_name(), _mirror_trail(trail, symmetry, by_key),
                                      mirror_of=a.name)
                        chains.extend([a, b])
                        done |= keys
                        continue
            sym_trail = _symmetric_trail(comp, symmetry, by_key)
            if sym_trail is not None and (not max_fingers or len(sym_trail) <= max_fingers):
                sym_trail = _apply_diff_pair_pattern(sym_trail, symmetry, diff_pair_pattern)
                chains.append(_as_chain(new_name(), sym_trail, self_symmetric=True))
                done |= keys
                continue
            # Fallback: mirror pairs as separate mirrored chains, fixed fingers alone.
            # When edge_dummies is enabled, allow mirror-paired dummies on a sigma-fixed
            # net to wrap compatible sigma-fixed active chains (e.g. a tail transistor
            # flanked by its left/right mirror dummies).
            pair_half, fixed = [], []
            seen = set()
            for f in comp:
                g = _map_finger(f, symmetry, by_key)
                if g.key == f.key:
                    fixed.append(f)
                elif f.key not in seen:
                    seen.update({f.key, g.key})
                    pair_half.append(f)
            if edge_dummies and any(is_dummy_finger(f) for f in comp):
                pair_act = [f for f in pair_half if not is_dummy_finger(f)]
                pair_dum = [f for f in pair_half if is_dummy_finger(f)]
                fixed_act = [f for f in fixed if not is_dummy_finger(f)]
                fixed_dum = [f for f in fixed if is_dummy_finger(f)]

                # 1. Pair-half actives absorb matching pair-half dummies on their outer edges.
                rem_pair_dum = list(pair_dum)
                for sub in _components(pair_act) if pair_act else []:
                    sub_trails = _trails(sub)
                    wrapped, rem_pair_dum = _attach_dummies_to_trails(sub_trails, rem_pair_dum)
                    for trail in wrapped:
                        for piece in _split(trail, max_fingers):
                            a = _as_chain(new_name(), piece)
                            b = _as_chain(new_name(), _mirror_trail(piece, symmetry, by_key),
                                          mirror_of=a.name)
                            chains.extend([a, b])

                # 2. Fixed actives absorb remaining mirror-paired dummies on sigma-fixed nets
                #    symmetrically at BOTH outer edges, plus any fixed dummies.
                fixed_dum_nets = [
                    d.source for d in rem_pair_dum
                    if symmetry.net_map.get(d.source, d.source) == d.source
                ]
                rem_fixed_dum = list(fixed_dum)
                for sub in _components(fixed_act) if fixed_act else []:
                    sub_trails = _trails(sub, start_pref=fixed_dum_nets)
                    for raw_trail in sub_trails:
                        trail = list(_rotate_circuit_to(raw_trail, fixed_dum_nets))
                        # Wrap symmetrically with any mirror-paired dummy whose net matches both ends.
                        while True:
                            left_net, right_net = trail[0][1], trail[-1][2]
                            match_idx = next(
                                (
                                    idx for idx, d in enumerate(rem_pair_dum)
                                    if d.source == left_net
                                    and _map_finger(d, symmetry, by_key).source == right_net
                                ),
                                None,
                            )
                            if match_idx is None:
                                break
                            d = rem_pair_dum.pop(match_idx)
                            m = _map_finger(d, symmetry, by_key)
                            trail = [(d, left_net, left_net)] + trail + [(m, right_net, right_net)]
                        wrapped_f, rem_fixed_dum = _attach_dummies_to_trails([trail], rem_fixed_dum)
                        for piece in _split(wrapped_f[0], max_fingers):
                            chains.append(_as_chain(new_name(), piece, self_symmetric=_palindrome(piece, symmetry)))

                # 3. Any unmatched dummies remain standalone chains (full finger coverage).
                for sub in _components(rem_pair_dum) if rem_pair_dum else []:
                    for trail in _trails(sub):
                        for piece in _split(trail, max_fingers):
                            a = _as_chain(new_name(), piece)
                            b = _as_chain(new_name(), _mirror_trail(piece, symmetry, by_key),
                                          mirror_of=a.name)
                            chains.extend([a, b])
                for sub in _components(rem_fixed_dum) if rem_fixed_dum else []:
                    for trail in _trails(sub):
                        for piece in _split(trail, max_fingers):
                            chains.append(_as_chain(new_name(), piece, self_symmetric=_palindrome(piece, symmetry)))
                done |= keys
                continue

            for sub in _components(pair_half) if pair_half else []:
                for trail in _trails(sub):
                    for piece in _split(trail, max_fingers):
                        a = _as_chain(new_name(), piece)
                        b = _as_chain(new_name(), _mirror_trail(piece, symmetry, by_key),
                                      mirror_of=a.name)
                        chains.extend([a, b])
            for sub in _components(fixed) if fixed else []:
                for trail in _trails(sub):
                    for piece in _split(trail, max_fingers):
                        chains.append(_as_chain(new_name(), piece, self_symmetric=_palindrome(piece, symmetry)))
            done |= keys
    covered = sorted(f.key for c in chains for f in c.fingers)
    if covered != sorted(f.key for f in fingers):
        raise ValueError("chains do not cover every finger exactly once")
    for c in chains:
        for f, a, b in zip(c.fingers, c.segment_nets, c.segment_nets[1:]):
            if {f.source, f.drain} != {a, b} and not (f.source == f.drain == a == b):
                raise ValueError(f"chain {c.name} shares diffusion across distinct nets")
    return tuple(chains)


def _palindrome(trail, sym) -> bool:
    nets = [trail[0][1]] + [b for _, _, b in trail]
    gates = [f.gate for f, _, _ in trail]
    m = lambda n: sym.net_map.get(n, n) if sym else n
    return [m(n) for n in reversed(nets)] == nets and [m(g) for g in reversed(gates)] == gates


def dummy_edge_metrics(chains: Sequence[Chain]) -> Dict[str, int]:
    """Audit where electrical dummy MOS fingers (``S == D``) sit across ``chains``.

    Returns counts of total dummy fingers, dummies placed in contiguous outer
    edge positions of chains containing active fingers, dummies buried in the
    interior between active fingers, and orphan dummy-only chains.
    """
    total = outer = interior = orphan_chains = 0
    for c in chains:
        flags = [is_dummy_finger(f) for f in c.fingers]
        n_dum = sum(flags)
        if not n_dum:
            continue
        total += n_dum
        if n_dum == len(flags):
            orphan_chains += 1
            continue
        first_act = flags.index(False)
        last_act = len(flags) - 1 - flags[::-1].index(False)
        n_outer = first_act + (len(flags) - 1 - last_act)
        outer += n_outer
        interior += n_dum - n_outer
    return {
        "dummy_fingers": total,
        "outer_edge_dummies": outer,
        "interior_dummies": interior,
        "orphan_dummy_chains": orphan_chains,
    }


def chains_report(chains: Sequence[Chain]) -> Dict[str, object]:
    shared = sum(c.size - 1 for c in chains)
    return {"schema": SCHEMA, "chains": len(chains), "fingers": sum(c.size for c in chains),
            "shared_segments": shared,
            "mirror_pairs": sum(1 for c in chains if c.mirror_of),
            "self_symmetric": sum(1 for c in chains if c.self_symmetric),
            "max_fingers": max((c.size for c in chains), default=0),
            **dummy_edge_metrics(chains)}
