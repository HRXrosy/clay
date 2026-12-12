"""Placement constraint kinds of ``solve_blocks`` (design doc §5.3, step S3b).

Before S3b the solver built every constraint kind inline, so a new kind of
placement requirement (common centroid, a matching-distance limit, a keep-out)
meant editing the solver - which carries a frozen verification spec and the
determinism proof. Each kind is now a registered plug-in:

* ``name`` - the key a caller uses to pass its data;
* ``phase`` - where in the model it is added: ``variants`` (right after the
  orientation selectors exist) or ``placement`` (after the envelope and the
  symmetry axis exist);
* ``objective_level`` - 0: hard constraint; 2: soft cost, minimised after area
  by the solver's second stage (design doc §2.1);
* ``add(ctx, data)`` - adds its variables and constraints to the model.

Order is part of the contract: CP-SAT's search depends on the order in which a
model is built, so the built-in kinds run at the points and in the order the
inline code used (``BUILTIN_ORDER``); other kinds run after them, sorted by
name, never in registration order. A kind given no data adds nothing, so
registering a kind cannot change any existing model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping

PHASES = ("variants", "placement")
BUILTIN_ORDER = ("ties", "mirror_pairs", "centred", "soft_centred")


@dataclass(frozen=True)
class ConstraintKind:
    name: str
    phase: str
    objective_level: int
    add: Callable[[Any, Any], None]
    summary: str

    def __post_init__(self):
        if self.phase not in PHASES:
            raise ValueError(f"{self.name}: phase must be one of {PHASES}")
        if self.objective_level not in (0, 2):
            raise ValueError(f"{self.name}: objective_level is 0 (hard) or 2 (soft)")


REGISTRY: Dict[str, ConstraintKind] = {}


def register(kind: ConstraintKind) -> ConstraintKind:
    if kind.name in REGISTRY:
        raise ValueError(f"constraint kind {kind.name!r} is already registered")
    REGISTRY[kind.name] = kind
    return kind


def run_phase(phase: str, ctx, data: Mapping[str, Any]) -> None:
    """Add every kind of ``phase`` that has data: built-ins in their fixed
    order, then any other kind sorted by name."""
    unknown = sorted(set(data) - set(REGISTRY))
    if unknown:
        raise ValueError(f"unknown placement constraint kinds {unknown}; "
                         f"registered: {sorted(REGISTRY)}")
    order = [n for n in BUILTIN_ORDER if n in REGISTRY] + \
        sorted(n for n in REGISTRY if n not in BUILTIN_ORDER)
    for name in order:
        kind = REGISTRY[name]
        if kind.phase == phase and data.get(name):
            kind.add(ctx, data[name])


# ------------------------------------------------------------ built-in kinds
# The bodies below are the solver's pre-S3b inline code, moved unchanged.


def _ties(ctx, ties):
    m, sel, variants = ctx.m, ctx.sel, ctx.variants
    for a, b in ties:
        if a in sel or b in sel:
            if len(variants[a]) != len(variants[b]):
                raise ValueError(f"tied blocks {a!r}/{b!r} offer different variant counts")
            for sa, sb in zip(sel[a], sel[b]):
                m.Add(sa == sb)


def _mirror_pairs(ctx, pairs):
    if ctx.axis_var is None:
        return
    m, xs, ys, off, other = ctx.m, ctx.xs, ctx.ys, ctx.off, 1 - ctx.along
    for a, b in pairs:
        m.Add(ctx.centre2(a) + ctx.centre2(b) == 2 * ctx.axis_var)
        pa = ys[a] if other == 1 else xs[a]
        pb = ys[b] if other == 1 else xs[b]
        m.Add(pa + off(a, "outer", other) == pb + off(b, "outer", other))


def _centred(ctx, centred):
    if ctx.axis_var is None:
        return
    # Check if all centred blocks share a single constant centre-sum parity.
    # When they do (e.g. symmetric vertical-axis chains), enforce exact equality
    # so existing models remain bit-identical. When blocks have mixed grid
    # parities (e.g. heterogeneous-width chains on a horizontal axis), exact
    # equality is mathematically impossible on the manufacturing grid; snap
    # axis_var to even doubled-grid coordinates and allow <=1 (half a grid step).
    along = ctx.along
    parities = set()
    has_variants = False
    for n in centred:
        if n in ctx.sel:
            has_variants = True
            break
        box = ctx.variants[n][0]["outer"]
        parities.add((box[along] + box[along + 2]) & 1)
    if not has_variants and len(parities) <= 1:
        for n in centred:
            ctx.m.Add(ctx.centre2(n) == ctx.axis_var)
        return
    axis_half = ctx.m.NewIntVar(-ctx.big // 2, ctx.big // 2, "axis_half")
    ctx.m.Add(ctx.axis_var == 2 * axis_half)
    for i, n in enumerate(centred):
        dev = ctx.m.NewIntVar(0, 1, f"cpar_{i}")
        ctx.m.AddAbsEquality(dev, ctx.centre2(n) - ctx.axis_var)


def _soft_centred(ctx, soft_centred):
    if ctx.axis_var is None:
        return
    m = ctx.m
    for n in soft_centred:
        dev = m.NewIntVar(0, 4 * ctx.big, "")
        m.AddAbsEquality(dev, ctx.centre2(n) - ctx.axis_var)
        ctx.soft_terms.append(dev)


def _max_separation(ctx, limits):
    """``(a, b, distance_nm)``: the outer-box centres of ``a`` and ``b`` are at
    most ``distance_nm`` apart in Manhattan distance. A matching-distance
    limit for devices that must see the same gradients; it needs no axis."""
    m, xs, ys, off = ctx.m, ctx.xs, ctx.ys, ctx.off
    for i, (a, b, dist) in enumerate(limits):
        cx = [2 * xs[n] + off(n, "outer", 0) + off(n, "outer", 2) for n in (a, b)]
        cy = [2 * ys[n] + off(n, "outer", 1) + off(n, "outer", 3) for n in (a, b)]
        dx = m.NewIntVar(0, 4 * ctx.big, f"msx_{i}")
        dy = m.NewIntVar(0, 4 * ctx.big, f"msy_{i}")
        m.AddAbsEquality(dx, cx[0] - cx[1])
        m.AddAbsEquality(dy, cy[0] - cy[1])
        # Centres are doubled coordinates; the limit is floored to the grid.
        m.Add(dx + dy <= 2 * (int(dist) // ctx.grid))


def _co_cell_aspect(ctx, pairs):
    """``(a, b)``: two multi-plane blocks from one subcircuit pick matching
    long-axis orientation (both horizontal or both vertical)."""
    m, sel, variants = ctx.m, ctx.sel, ctx.variants
    for a, b in pairs:
        va, vb = variants[a], variants[b]

        def _is_horiz(entry):
            box = entry["outer"]
            return (box[2] - box[0]) >= (box[3] - box[1])

        ha = [_is_horiz(e) for e in va]
        hb = [_is_horiz(e) for e in vb]
        if a not in sel and b not in sel:
            if ha[0] != hb[0]:
                raise ValueError(f"co_cell_aspect: fixed blocks {a!r} and {b!r} have mismatched orientation")
            continue
        expr_a = (1 if ha[0] else 0) if a not in sel else sum(
            s for s, h in zip(sel[a], ha) if h
        )
        expr_b = (1 if hb[0] else 0) if b not in sel else sum(
            s for s, h in zip(sel[b], hb) if h
        )
        m.Add(expr_a == expr_b)


def _co_cell_align(ctx, pairs):
    """``(a, b)``: align outer-box centres of two different-plane blocks from
    the same subcircuit instance to within half a manufacturing grid step
    (``<= 1`` in doubled grid coordinates, handling odd/even width parity)."""
    m, xs, ys, off = ctx.m, ctx.xs, ctx.ys, ctx.off
    for a, b in pairs:
        cx_a = 2 * xs[a] + off(a, "outer", 0) + off(a, "outer", 2)
        cx_b = 2 * xs[b] + off(b, "outer", 0) + off(b, "outer", 2)
        cy_a = 2 * ys[a] + off(a, "outer", 1) + off(a, "outer", 3)
        cy_b = 2 * ys[b] + off(b, "outer", 1) + off(b, "outer", 3)
        m.Add(cx_a - cx_b <= 1)
        m.Add(cx_b - cx_a <= 1)
        m.Add(cy_a - cy_b <= 1)
        m.Add(cy_b - cy_a <= 1)


def _pair_proximity(ctx, pairs):
    """``(a, b)``: soft cost minimising Manhattan centre-to-centre distance
    between mirrored matched blocks in stage 2."""
    m, xs, ys, off = ctx.m, ctx.xs, ctx.ys, ctx.off
    for i, (a, b) in enumerate(pairs):
        cx_a = 2 * xs[a] + off(a, "outer", 0) + off(a, "outer", 2)
        cx_b = 2 * xs[b] + off(b, "outer", 0) + off(b, "outer", 2)
        cy_a = 2 * ys[a] + off(a, "outer", 1) + off(a, "outer", 3)
        cy_b = 2 * ys[b] + off(b, "outer", 1) + off(b, "outer", 3)
        dx = m.NewIntVar(0, 4 * ctx.big, f"ppx_{i}")
        dy = m.NewIntVar(0, 4 * ctx.big, f"ppy_{i}")
        m.Add(dx >= cx_a - cx_b)
        m.Add(dx >= cx_b - cx_a)
        m.Add(dy >= cy_a - cy_b)
        m.Add(dy >= cy_b - cy_a)
        ctx.soft_terms.append(dx)
        ctx.soft_terms.append(dy)


def _net_hpwl(ctx, net_groups):
    """``(blocks, weight)``: soft half-perimeter wirelength (HPWL) over block
    outer-box centres (doubled grid units), minimised in stage 2.

    Completely coordinate-free and translation-invariant: operates purely on
    relative centre differences between electrically connected blocks using
    pure linear inequalities (no reified Min/Max/Abs variables).
    """
    m, xs, ys, off = ctx.m, ctx.xs, ctx.ys, ctx.off
    for i, (blocks_seq, weight) in enumerate(net_groups):
        if len(blocks_seq) < 2 or int(weight) <= 0:
            continue
        cxs = [2 * xs[n] + off(n, "outer", 0) + off(n, "outer", 2) for n in blocks_seq]
        cys = [2 * ys[n] + off(n, "outer", 1) + off(n, "outer", 3) for n in blocks_seq]
        if len(blocks_seq) == 2:
            dx = m.NewIntVar(0, 4 * ctx.big, f"hpx_{i}")
            dy = m.NewIntVar(0, 4 * ctx.big, f"hpy_{i}")
            m.Add(dx >= cxs[0] - cxs[1])
            m.Add(dx >= cxs[1] - cxs[0])
            m.Add(dy >= cys[0] - cys[1])
            m.Add(dy >= cys[1] - cys[0])
            span = dx + dy
        else:
            xlo = m.NewIntVar(0, 4 * ctx.big, f"hpxlo_{i}")
            xhi = m.NewIntVar(0, 4 * ctx.big, f"hpxhi_{i}")
            ylo = m.NewIntVar(0, 4 * ctx.big, f"hpylo_{i}")
            yhi = m.NewIntVar(0, 4 * ctx.big, f"hpyhi_{i}")
            for cx in cxs:
                m.Add(xlo <= cx)
                m.Add(cx <= xhi)
            for cy in cys:
                m.Add(ylo <= cy)
                m.Add(cy <= yhi)
            span = (xhi - xlo) + (yhi - ylo)
        ctx.soft_terms.append(int(weight) * span)


def _passive_sandwich(ctx, specs):
    """``(p1, p2, core_blocks, overhang_nm[, corridor_nm])``: active MOS core
    blocks sit between the mirrored framing passive pair ``(p1, p2)`` along
    the symmetry direction (with optional ``corridor_nm`` routing channel on
    each side) and within ``p1``'s transverse span plus ``overhang_nm``.

    Because ``(p1, p2)`` is a mirror pair about the symmetry axis, placing
    ``p1`` on the lower side and ``p2`` on the upper side breaks flip symmetry
    without losing optimality and keeps every inequality purely linear (no
    reified Booleans).
    """
    if ctx.along is None:
        return
    m, coord = ctx.m, ctx.coord
    along = ctx.along
    trans = 1 - along
    for spec in specs:
        p1, p2, core_blocks, overhang_nm = spec[:4]
        corridor_nm = spec[4] if len(spec) > 4 else 0
        if not core_blocks:
            continue
        ov_u = int(overhang_nm) // ctx.grid
        corr_u = -(-int(corridor_nm) // ctx.grid) if corridor_nm > 0 else 0
        p1_hi = coord(p1, "outer", along + 2)
        p2_lo = coord(p2, "outer", along)
        p1_tlo, p1_thi = coord(p1, "outer", trans), coord(p1, "outer", trans + 2)
        m.Add(p1_hi + 2 * corr_u <= p2_lo)
        for n in core_blocks:
            n_lo, n_hi = coord(n, "outer", along), coord(n, "outer", along + 2)
            n_tlo, n_thi = coord(n, "outer", trans), coord(n, "outer", trans + 2)
            m.Add(p1_hi + corr_u <= n_lo)
            m.Add(n_hi + corr_u <= p2_lo)
            m.Add(n_tlo >= p1_tlo - ov_u)
            m.Add(n_thi <= p1_thi + ov_u)


def _aspect_ratio(ctx, bounds):
    """``(min_ratio, max_ratio)``: keep overall floorplan ``width / height``
    within ``[min_ratio, max_ratio]`` using exact integer linear inequalities."""
    if not bounds or ctx.width is None or ctx.height is None:
        return
    lo, hi = bounds
    scale = 1000
    lo_i = max(1, int(round(float(lo) * scale)))
    hi_i = max(lo_i, int(round(float(hi) * scale)))
    ctx.m.Add(scale * ctx.width >= lo_i * ctx.height)
    ctx.m.Add(scale * ctx.width <= hi_i * ctx.height)


def _polarity_bands(ctx, spec):
    """``(upper_blocks, lower_blocks, gap_nm)``: stratify two block sets across
    one shared horizontal split ``y_split`` (pure linear inequalities, zero
    Booleans). Gracefully no-ops if either set is empty."""
    if not spec:
        return
    upper_blocks, lower_blocks, gap_nm = spec
    if not upper_blocks or not lower_blocks:
        return
    m, coord = ctx.m, ctx.coord
    gap_u = -(-int(gap_nm) // ctx.grid) if gap_nm > 0 else 0
    y_split = m.NewIntVar(0, ctx.big, "ysplit")
    for n in lower_blocks:
        m.Add(coord(n, "outer", 3) <= y_split)
    for n in upper_blocks:
        m.Add(y_split + gap_u <= coord(n, "outer", 1))


def _row_aligned_pairs(ctx, pairs):
    """``(a, b)``: align outer-box Y centres of two matched blocks in the same
    horizontal polarity band (to within half a grid step, pure linear)."""
    m, ys, off = ctx.m, ctx.ys, ctx.off
    for a, b in pairs:
        cy_a = 2 * ys[a] + off(a, "outer", 1) + off(a, "outer", 3)
        cy_b = 2 * ys[b] + off(b, "outer", 1) + off(b, "outer", 3)
        m.Add(cy_a - cy_b <= 1)
        m.Add(cy_b - cy_a <= 1)


def _signal_flow_order(ctx, spec):
    """``(coord_axis, direction, hard_pairs, soft_pairs, weight)``: monotonic
    signal-flow ordering along X (``coord_axis=0``) or Y (``coord_axis=1``).

    ``direction=+1`` enforces ``c(early) <= c(late)`` (left-to-right or
    bottom-to-top); ``direction=-1`` enforces the reverse. Pure linear
    inequalities with zero Booleans.
    """
    if not spec:
        return
    coord_axis, direction, hard_pairs, soft_pairs, weight = spec
    m, off = ctx.m, ctx.off
    pos = ctx.xs if coord_axis == 0 else ctx.ys

    def centre(n):
        return 2 * pos[n] + off(n, "outer", coord_axis) + off(n, "outer", coord_axis + 2)

    for u, v in hard_pairs:
        cu, cv = centre(u), centre(v)
        if direction > 0:
            m.Add(cu <= cv)
        else:
            m.Add(cv <= cu)

    if int(weight) > 0:
        for i, (u, v) in enumerate(soft_pairs):
            cu, cv = centre(u), centre(v)
            viol = m.NewIntVar(0, 4 * ctx.big, f"sfv_{i}")
            if direction > 0:
                m.Add(viol >= cu - cv)
            else:
                m.Add(viol >= cv - cu)
            ctx.soft_terms.append(int(weight) * viol)


register(ConstraintKind("ties", "variants", 0, _ties,
                        "mirror pair: the two blocks choose the same variant index"))
register(ConstraintKind("co_cell_aspect", "variants", 0, _co_cell_aspect,
                        "co-cell multi-plane blocks match long-axis orientation"))
register(ConstraintKind("mirror_pairs", "placement", 0, _mirror_pairs,
                        "mirror pair: centres symmetric about the axis, aligned across it"))
register(ConstraintKind("centred", "placement", 0, _centred,
                        "block centre on the symmetry axis"))
register(ConstraintKind("soft_centred", "placement", 2, _soft_centred,
                        "distance of the block centre to the axis, minimised after area"))
register(ConstraintKind("max_separation", "placement", 0, _max_separation,
                        "two blocks' centres within a Manhattan distance (matching)"))
register(ConstraintKind("co_cell_align", "placement", 0, _co_cell_align,
                        "co-cell multi-plane blocks centre-aligned to manufacturing grid"))
register(ConstraintKind("pair_proximity", "placement", 2, _pair_proximity,
                        "soft Manhattan proximity between mirrored matched blocks"))
register(ConstraintKind("net_hpwl", "placement", 2, _net_hpwl,
                        "soft half-perimeter wirelength over electrically connected blocks"))
register(ConstraintKind("passive_sandwich", "placement", 0, _passive_sandwich,
                        "active MOS core sandwiched between mirrored framing passive pair"))
register(ConstraintKind("aspect_ratio", "placement", 0, _aspect_ratio,
                        "overall floorplan width/height bounded within [min_ratio, max_ratio]"))
register(ConstraintKind("polarity_bands", "placement", 0, _polarity_bands,
                        "stratify PMOS and NMOS blocks into upper/lower horizontal bands"))
register(ConstraintKind("row_aligned_pairs", "placement", 0, _row_aligned_pairs,
                        "align matched MOS mirror pairs horizontally in the same polarity row"))
register(ConstraintKind("signal_flow_order", "placement", 2, _signal_flow_order,
                        "monotonic topological signal-flow progression from inputs to outputs"))


__all__ = ["ConstraintKind", "REGISTRY", "BUILTIN_ORDER", "PHASES", "register", "run_phase"]
