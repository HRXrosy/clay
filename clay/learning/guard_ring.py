"""Parameterised, cross-PDK substrate guard ring (ptap) and N-well ties (ntap).

All dimensions and layers are read from the PDK semantic pack (zero hardcoded
PDK constants or coordinates), and bulk net names are read from the flattened
SPICE netlist (zero hardcoded VDD/VSS strings).

Supported modes (``I15`` ``guard_ring`` relation):
* ``"off"``: no taps added;
* ``"ptap_ring"``: perimeter P-substrate guard ring around the placed layout;
* ``"full"``: perimeter P-substrate guard ring plus N-well tie strips (ntap)
  for every PMOS N-well island that has a DRC-clean side.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import klayout.db as db


def _ceil_grid(v: int, g: int) -> int:
    return ((int(v) + g - 1) // g) * g


def _floor_grid(v: int, g: int) -> int:
    return (int(v) // g) * g


def _bulk_nets(circuit, kind: str) -> set[str]:
    return {d.net("b") for d in circuit.devices if d.cls == "mos" and d.kind == kind}


def _well_owner(well, domains, wells_nm):
    """Resolve the original well envelope, including after a tap extends it."""
    if wells_nm is None:
        if len(domains) == 1:
            return next(iter(domains))
        raise ValueError("multiple PMOS bulk nets require placement wells_nm")
    region = db.Region(well)
    owners = [net for net, box in wells_nm.items()
              if not (db.Region(db.Box(*box)) & region).is_empty()]
    if (len(owners) != 1 or owners[0] not in domains
            or not (db.Region(db.Box(*wells_nm[owners[0]])) - region).is_empty()):
        raise ValueError(f"ambiguous or missing PMOS well owner at {well.bbox()}: {owners}")
    return owners[0]


def _regions(layout: db.Layout, pack) -> Dict[str, db.Region]:
    top = layout.top_cell()
    out: Dict[str, db.Region] = {}
    for role, (ln, dt) in pack.layers.items():
        idx = layout.find_layer(ln, dt)
        out[role] = db.Region(top.begin_shapes_rec(idx)).merged() if idx is not None else db.Region()
    return out


def _place_cuts_along_bar(bar: db.Box, *, cut: int, enc: int, pitch: int, g: int,
                          horizontal: bool) -> List[db.Box]:
    """Place evenly spaced, on-grid square cuts centered along a bar."""
    cuts: List[db.Box] = []
    if horizontal:
        cy = (bar.bottom + bar.top) // 2
        y0 = _floor_grid(cy - cut // 2, g)
        if y0 < bar.bottom + enc:
            y0 = _ceil_grid(bar.bottom + enc, g)
        if y0 + cut > bar.top - enc:
            return []
        x_start = _ceil_grid(bar.left + enc, g)
        x_end = _floor_grid(bar.right - enc - cut, g)
        if x_end < x_start:
            return []
        x = x_start
        while x <= x_end:
            cuts.append(db.Box(x, y0, x + cut, y0 + cut))
            x += pitch
    else:
        cx = (bar.left + bar.right) // 2
        x0 = _floor_grid(cx - cut // 2, g)
        if x0 < bar.left + enc:
            x0 = _ceil_grid(bar.left + enc, g)
        if x0 + cut > bar.right - enc:
            return []
        y_start = _ceil_grid(bar.bottom + enc, g)
        y_end = _floor_grid(bar.top - enc - cut, g)
        if y_end < y_start:
            return []
        y = y_start
        while y <= y_end:
            cuts.append(db.Box(x0, y, x0 + cut, y + cut))
            y += pitch
    return cuts


def add_guard_ring(layout: db.Layout, circuit, pack, *, mode: str = "full",
                   margin_factor: float = 1.0,
                   contact_pitch_factor: float = 2.0, wells_nm=None) -> Dict[str, object]:
    """Insert DRC-clean, PDK-parameterised ntap strips and/or a perimeter ptap
    guard ring into ``layout`` in place.

    Pass the placement's wells_nm mapping for multiple PMOS body domains.
    A single substrate ring cannot represent multiple NMOS body nets.
    Returns a structured audit summary of what was added.
    """
    if mode == "off":
        return {"mode": "off", "ptap_cuts": 0, "ntap_strips": 0, "ntap_cuts": 0}
    if mode not in ("ptap_ring", "full"):
        raise ValueError(f"guard_ring mode must be 'off', 'ptap_ring', or 'full'; got {mode!r}")

    top = layout.top_cell()
    g = pack.nm("grid")
    cut = pack.nm("cut")
    cut_sp = pack.nm("cut_space")
    m_over = pack.nm("metal_over_cut")
    m_w = pack.nm("metal_width")
    m_sp = pack.nm("metal_space")
    m_area = pack.nm("metal_area")
    a_sp = pack.nm("active_space")
    w_over = pack.nm("well_over_active")
    w_opp = pack.nm("well_to_opposite_active")
    w_sp = pack.nm("well_space") if pack.has("well_space") else w_opp
    imp_over = pack.nm("implant_over_active")
    imp_opp = pack.nm("implant_to_opposite_active")
    imp_sp = pack.nm("implant_space")
    imp_area = pack.nm("implant_area")
    g_cut_to_diff = pack.nm("gate_cut_to_active")

    tap_role = "tap" if "tap" in pack.layers else "active"
    enc = max(
        pack.nm("cut_to_active"),
        pack.nm("tap_cut_enclosure") if (tap_role == "tap" and pack.has("tap_cut_enclosure")) else 0,
    )
    tap_t = _ceil_grid(max(cut + 2 * enc, m_w), g)
    metal_t = _ceil_grid(max(cut + 2 * m_over, m_w), g)
    pitch = _ceil_grid(cut + max(cut_sp, int(round(float(contact_pitch_factor) * cut_sp))), g)

    n_bulks = _bulk_nets(circuit, "nmos")
    if len(n_bulks) > 1:
        raise ValueError("a single ptap ring cannot serve multiple NMOS bulk nets")
    n_bulk = next(iter(n_bulks), None)
    p_bulks = _bulk_nets(circuit, "pmos")
    m1_label_layer = pack.annotation_layers.get("metal1")

    def layer_idx(role: str) -> int:
        return layout.layer(*pack.layer(role))

    # ------------------------------------------------------------------ ntap
    ntap_strips = 0
    ntap_cuts_total = 0
    ntap_boxes: List[List[int]] = []

    ntap_nets: List[str] = []
    if mode == "full" and p_bulks:
        R = _regions(layout, pack)
        well = R["nwell"]
        poly = R["poly"]
        m1 = R["metal1"]
        diff_all = R["active"] + (R["tap"] if "tap" in R else db.Region())
        mos_active = R["active"].interacting(poly)
        pdiff = mos_active & R["pplus"] if "pplus" in R else db.Region()
        ndiff = mos_active - pdiff
        rpm = R.get("rpm", db.Region())
        pplus_no_rpm = (R["pplus"] - rpm) if "pplus" in R else db.Region()
        nplus_reg = R.get("nplus", db.Region())

        # Minimum strip length guaranteeing metal1_area and implant_area
        min_len_m = _ceil_grid((m_area + metal_t - 1) // metal_t, g)
        nplus_t = tap_t + 2 * imp_over
        min_len_imp = _ceil_grid((imp_area + nplus_t - 1) // nplus_t, g)
        min_strip_len = max(min_len_m, min_len_imp, _ceil_grid(cut + 2 * enc, g))

        # Resolve every domain before modifying any layer. Varactor-only
        # islands do not need PMOS taps.
        owned_wells = [(wp, _well_owner(wp, p_bulks, wells_nm)) for wp in well.each()
                       if not (pdiff & db.Region(wp)).is_empty()]
        for wp, p_bulk in owned_wells:
            w_reg = db.Region(wp)
            wb = wp.bbox()
            other_wells = well - w_reg

            # Build DRC-forbidden keepout for an ntap diffusion rectangle:
            # clear of existing diff, poly, metal1, pdiff implant keepout, and
            # existing nplus spacing. Inside the well we allow carving closed
            # pplus filler away from nbox (verified strictly against pplus DRC).
            forb_core = (
                diff_all.sized(a_sp)
                | poly.sized(g_cut_to_diff + enc)
                | m1.sized(m_sp + max(0, (metal_t - tap_t) // 2))
                | pdiff.sized(imp_over + imp_opp)
                | nplus_reg.sized(imp_over + imp_sp)
            ).merged()
            forb_ext = (
                forb_core
                | pplus_no_rpm.sized(imp_over)
                | ndiff.sized(w_over + w_opp)
                | other_wells.sized(w_over + w_sp)
            ).merged()

            # 1) Prefer open pockets *inside* the existing PMOS NWELL (zero well growth).
            # 2) Otherwise scan partial clear segments along the 4 outer edges of wb.
            off = _ceil_grid(max(a_sp, imp_over + imp_opp, m_sp + m_over), g)
            candidate_boxes: List[Tuple[bool, db.Box]] = []

            legal_inside = (w_reg.sized(-w_over) - forb_core).merged()
            # Decompose complex/L-shaped legal pockets into exact Manhattan rectangles
            # (both horizontal and vertical strips via KLayout's built-in trapezoid decomposition).
            for rect_poly in legal_inside.decompose_trapezoids().each():
                rb = rect_poly.bbox()
                if rb.width() >= min_strip_len and rb.height() >= tap_t:
                    cy = (rb.bottom + rb.top) // 2
                    y0 = _floor_grid(cy - tap_t // 2, g)
                    y0 = max(rb.bottom, min(y0, rb.top - tap_t))
                    sl = db.Box(rb.left, y0, rb.right, y0 + tap_t)
                    if (db.Region(sl) - legal_inside).is_empty():
                        candidate_boxes.append((True, sl))
                if rb.height() >= min_strip_len and rb.width() >= tap_t:
                    cx = (rb.left + rb.right) // 2
                    x0 = _floor_grid(cx - tap_t // 2, g)
                    x0 = max(rb.left, min(x0, rb.right - tap_t))
                    sl = db.Box(x0, rb.bottom, x0 + tap_t, rb.top)
                    if (db.Region(sl) - legal_inside).is_empty():
                        candidate_boxes.append((False, sl))

            outer_bars = [
                (True, db.Box(wb.left + w_over, wb.top + off, wb.right - w_over, wb.top + off + tap_t)),
                (True, db.Box(wb.left + w_over, wb.bottom - off - tap_t, wb.right - w_over, wb.bottom - off)),
                (False, db.Box(wb.left - off - tap_t, wb.bottom + w_over, wb.left - off, wb.top - w_over)),
                (False, db.Box(wb.right + off, wb.bottom + w_over, wb.right + off + tap_t, wb.top - w_over)),
            ]
            for horiz, bar in outer_bars:
                avail = (db.Region(bar) - forb_ext).merged()
                for piece in avail.each():
                    pb = piece.bbox()
                    if horiz and pb.height() >= tap_t and pb.width() >= min_strip_len:
                        sl = db.Box(pb.left, bar.bottom, pb.right, bar.top)
                        if (db.Region(sl) - avail).is_empty():
                            candidate_boxes.append((True, sl))
                    elif (not horiz) and pb.width() >= tap_t and pb.height() >= min_strip_len:
                        sl = db.Box(bar.left, pb.bottom, bar.right, pb.top)
                        if (db.Region(sl) - avail).is_empty():
                            candidate_boxes.append((False, sl))

            # Pick the longest DRC-clean candidate
            candidate_boxes.sort(
                key=lambda item: (item[1].width() if item[0] else item[1].height()),
                reverse=True,
            )
            for horiz, tbox in candidate_boxes:
                tbox = db.Box(
                    _ceil_grid(tbox.left, g),
                    _ceil_grid(tbox.bottom, g),
                    _floor_grid(tbox.right, g),
                    _floor_grid(tbox.top, g),
                )
                if tbox.empty() or tbox.width() < (min_strip_len if horiz else tap_t) \
                        or tbox.height() < (tap_t if horiz else min_strip_len):
                    continue
                cuts = _place_cuts_along_bar(tbox, cut=cut, enc=enc, pitch=pitch, g=g, horizontal=horiz)
                if not cuts:
                    continue
                # Metal bar enclosing all cuts by metal_over_cut and meeting metal_area
                c_bbox = cuts[0]
                for cb in cuts[1:]:
                    c_bbox = c_bbox + cb
                mbox = c_bbox.enlarged(m_over)
                if horiz and mbox.height() < metal_t:
                    pad = _ceil_grid((metal_t - mbox.height() + 1) // 2, g)
                    mbox = db.Box(mbox.left, mbox.bottom - pad, mbox.right, mbox.top + pad)
                elif not horiz and mbox.width() < metal_t:
                    pad = _ceil_grid((metal_t - mbox.width() + 1) // 2, g)
                    mbox = db.Box(mbox.left - pad, mbox.bottom, mbox.right + pad, mbox.top)
                if mbox.area() < m_area:
                    if horiz:
                        need = _ceil_grid((m_area + mbox.height() - 1) // mbox.height(), g)
                        if need > mbox.width():
                            pad = _ceil_grid((need - mbox.width() + 1) // 2, g)
                            mbox = db.Box(mbox.left - pad, mbox.bottom, mbox.right + pad, mbox.top)
                    else:
                        need = _ceil_grid((m_area + mbox.width() - 1) // mbox.width(), g)
                        if need > mbox.height():
                            pad = _ceil_grid((need - mbox.height() + 1) // 2, g)
                            mbox = db.Box(mbox.left, mbox.bottom - pad, mbox.right, mbox.top + pad)
                nbox = tbox.enlarged(imp_over)
                # Extend nwell minimally around tbox (only if outside w_reg)
                wext = db.Box(
                    tbox.left - w_over,
                    tbox.bottom - w_over,
                    tbox.right + w_over,
                    tbox.top + w_over,
                )
                # Connect wext smoothly into wp via bridge if outside wb
                w_bridge = db.Box(
                    max(wb.left, min(wb.right, tbox.left - w_over)),
                    max(wb.bottom, min(wb.top, tbox.bottom - w_over)),
                    min(wb.right, max(wb.left, tbox.right + w_over)),
                    min(wb.top, max(wb.bottom, tbox.top + w_over)),
                )
                w_add = (db.Region(wext) | db.Region(wext + w_bridge)).merged() if (db.Region(wext) - w_reg).count() else db.Region()
                w_new_full = (w_reg | w_add).merged()

                # Strict KLayout DRC-clearance verification before accepting candidate
                t_reg = db.Region(tbox)
                m_reg = db.Region(mbox)
                n_reg = db.Region(nbox)
                if not (t_reg & diff_all).is_empty() or not t_reg.separation_check(diff_all, a_sp).is_empty():
                    continue
                if not (t_reg & poly).is_empty() or not t_reg.separation_check(poly, g_cut_to_diff + enc).is_empty():
                    continue
                if not (m_reg & m1).is_empty() or not m_reg.separation_check(m1, m_sp).is_empty():
                    continue
                if not (n_reg & pdiff).is_empty() or not n_reg.separation_check(pdiff, imp_opp).is_empty():
                    continue
                carved_pplus = None
                if not (n_reg & pplus_no_rpm).is_empty():
                    if "pplus" not in R:
                        continue
                    cand_pplus = (R["pplus"] - n_reg).merged()
                    if not (pdiff.sized(imp_over) - cand_pplus).is_empty():
                        continue
                    if not cand_pplus.space_check(imp_sp).is_empty():
                        continue
                    if not all(q.area() >= imp_area for q in cand_pplus.each()):
                        continue
                    carved_pplus = cand_pplus
                if not n_reg.separation_check(nplus_reg, imp_sp).is_empty():
                    continue
                if not (w_new_full & ndiff).is_empty() or not w_new_full.separation_check(ndiff, w_opp).is_empty():
                    continue
                if not (w_new_full & other_wells).is_empty() or not w_new_full.separation_check(other_wells, w_sp).is_empty():
                    continue
                if not w_new_full.width_check(pack.nm("well_width")).is_empty():
                    continue

                # Candidate is 100% DRC-clean: emit ntap + cuts + metal1 + nplus + nwell extension
                if carved_pplus is not None:
                    p_idx = layer_idx("pplus")
                    top.shapes(p_idx).clear()
                    top.shapes(p_idx).insert(carved_pplus)
                    R["pplus"] = carved_pplus
                    pplus_no_rpm = (carved_pplus - rpm).merged()
                top.shapes(layer_idx(tap_role)).insert(tbox)
                for cb in cuts:
                    top.shapes(layer_idx("contact")).insert(cb)
                top.shapes(layer_idx("metal1")).insert(mbox)
                if "nplus" in pack.layers:
                    top.shapes(layer_idx("nplus")).insert(nbox)
                if not w_add.is_empty():
                    top.shapes(layer_idx("nwell")).insert(w_add)
                if m1_label_layer is not None:
                    top.shapes(layout.layer(*m1_label_layer)).insert(db.Text(p_bulk, db.Trans(mbox.center())))

                # Update live regions so subsequent wells stay clear
                diff_all = (diff_all | t_reg).merged()
                m1 = (m1 | m_reg).merged()
                nplus_reg = (nplus_reg | n_reg).merged()
                well = (well | w_add).merged()
                ntap_nets.append(p_bulk)
                ntap_strips += 1
                ntap_cuts_total += len(cuts)
                ntap_boxes.append([tbox.left, tbox.bottom, tbox.right, tbox.top])
                break

    # ------------------------------------------------------------- ptap ring
    R_now = _regions(layout, pack)
    core_bbox = db.Box()
    for reg in R_now.values():
        if not reg.is_empty():
            core_bbox = core_bbox + reg.bbox() if not core_bbox.empty() else reg.bbox()
    if core_bbox.empty():
        return {"mode": mode, "ptap_cuts": 0, "ntap_strips": ntap_strips, "ntap_cuts": ntap_cuts_total}

    base_gap = max(w_opp, imp_sp, a_sp, m_sp, imp_opp, pack.nm("poly_space"), g_cut_to_diff)
    gap = _ceil_grid(int(round(base_gap * float(margin_factor))), g)

    pplus_in = db.Box(
        _floor_grid(core_bbox.left - gap, g),
        _floor_grid(core_bbox.bottom - gap, g),
        _ceil_grid(core_bbox.right + gap, g),
        _ceil_grid(core_bbox.top + gap, g),
    )
    ptap_in = pplus_in.enlarged(imp_over)
    ptap_out = ptap_in.enlarged(tap_t)
    pplus_out = ptap_out.enlarged(imp_over)

    # Ring geometries (continuous hollow Manhattan rings)
    ptap_ring = (db.Region(ptap_out) - db.Region(ptap_in)).merged()
    pplus_ring = (db.Region(pplus_out) - db.Region(pplus_in)).merged()

    # Metal1 ring centered on ptap ring, enclosing all cuts by metal_over_cut
    m_pad = max(0, (tap_t - metal_t) // 2)
    m_in = ptap_in.enlarged(_floor_grid(m_pad, g))
    m_out = ptap_out.enlarged(-_floor_grid(m_pad, g))
    # Guarantee metal1 ring width >= max(metal_t, cut + 2 * metal_over_cut)
    m_ring_w = m_out.top - m_in.top
    if m_ring_w < metal_t:
        m_in = ptap_in
        m_out = ptap_out
    m1_ring = (db.Region(m_out) - db.Region(m_in)).merged()

    # Cuts along the 4 ring bars (horizontal top/bottom, vertical left/right
    # inset at corners so adjacent bars never violate cut_space)
    bot_bar = db.Box(ptap_out.left, ptap_out.bottom, ptap_out.right, ptap_in.bottom)
    top_bar = db.Box(ptap_out.left, ptap_in.top, ptap_out.right, ptap_out.top)
    corner_inset = _ceil_grid(tap_t + cut_sp, g)
    left_bar = db.Box(ptap_out.left, ptap_out.bottom + corner_inset, ptap_in.left, ptap_out.top - corner_inset)
    right_bar = db.Box(ptap_in.right, ptap_out.bottom + corner_inset, ptap_out.right, ptap_out.top - corner_inset)

    ring_cuts = (
        _place_cuts_along_bar(bot_bar, cut=cut, enc=enc, pitch=pitch, g=g, horizontal=True)
        + _place_cuts_along_bar(top_bar, cut=cut, enc=enc, pitch=pitch, g=g, horizontal=True)
        + _place_cuts_along_bar(left_bar, cut=cut, enc=enc, pitch=pitch, g=g, horizontal=False)
        + _place_cuts_along_bar(right_bar, cut=cut, enc=enc, pitch=pitch, g=g, horizontal=False)
    )

    top.shapes(layer_idx(tap_role)).insert(ptap_ring)
    if "pplus" in pack.layers:
        top.shapes(layer_idx("pplus")).insert(pplus_ring)
    top.shapes(layer_idx("metal1")).insert(m1_ring)
    for cb in ring_cuts:
        top.shapes(layer_idx("contact")).insert(cb)
    if m1_label_layer is not None and n_bulk is not None:
        # Place bulk net label squarely inside the bottom bar of the metal1 ring
        lbl_pt = db.Point((m_out.left + m_out.right) // 2, (m_out.bottom + m_in.bottom) // 2)
        top.shapes(layout.layer(*m1_label_layer)).insert(db.Text(n_bulk, db.Trans(lbl_pt)))

    # Refresh cell boundary layer to enclose the new outer ring
    b_idx = layout.layer(*pack.boundary_layer)
    top.shapes(b_idx).clear()
    top.shapes(b_idx).insert(pplus_out)

    return {
        "mode": mode,
        "ptap_net": n_bulk,
        "ptap_ring_bbox_nm": [pplus_out.left, pplus_out.bottom, pplus_out.right, pplus_out.top],
        "ptap_cuts": len(ring_cuts),
        "ntap_net": next(iter(p_bulks)) if len(p_bulks) == 1 else None,
        "ntap_nets": ntap_nets,
        "ntap_strips": ntap_strips,
        "ntap_cuts": ntap_cuts_total,
        "ntap_boxes_nm": ntap_boxes,
    }


__all__ = ["add_guard_ring"]
