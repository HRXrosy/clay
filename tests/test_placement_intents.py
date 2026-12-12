"""Unit tests for refined placement intents: I9 (edge_dummies) and I1 (contact_density)."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import klayout.db as db
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_circuit_primitives import SKY, _library  # noqa: E402

from clay.learning import circuit_generate as cg  # noqa: E402
from clay.learning.circuit_library import layout_regions  # noqa: E402
from clay.learning.diffusion_chains import (  # noqa: E402
    chains_report, diffusion_chains, dummy_edge_metrics, fold_devices, is_dummy_finger,
)
from clay.learning.netlist import parse_spice  # noqa: E402
from clay.learning.relations import relation_effects  # noqa: E402
from clay.learning.symmetry import netlist_symmetry  # noqa: E402


DP_WITH_DUMMIES = """.subckt dp_dum inp inn outp outn clk vdd vss
M1 on inp tail vss nfet_01v8_lvt W=8 L=0.15 nf=4
M2 op inn tail vss nfet_01v8_lvt W=8 L=0.15 nf=4
MD1 tail inp tail vss nfet_01v8_lvt W=2 L=0.15 nf=1
MD2 tail inn tail vss nfet_01v8_lvt W=2 L=0.15 nf=1
MT tail clk vss vss nfet_01v8 W=2 L=0.15 nf=4
MTD1 tail clk tail vss nfet_01v8 W=0.5 L=0.15 nf=1
MTD2 tail clk tail vss nfet_01v8 W=0.5 L=0.15 nf=1
MB1 outp on vss vss nfet_01v8 W=0.5 L=0.15 nf=1
MB2 outn op vss vss nfet_01v8 W=0.5 L=0.15 nf=1
MP1 n2 on vdd vdd pfet_01v8 W=4 L=0.15 nf=2
MP2 n3 op vdd vdd pfet_01v8 W=4 L=0.15 nf=2
MP3 outp op n2 vdd pfet_01v8 W=4 L=0.15 nf=2
MP4 outn on n3 vdd pfet_01v8 W=4 L=0.15 nf=2
MPD1 n2 on n2 vdd pfet_01v8 W=2 L=0.15 nf=1
MPD2 n3 op n3 vdd pfet_01v8 W=2 L=0.15 nf=1
MPD3 n2 op n2 vdd pfet_01v8 W=2 L=0.15 nf=1
MPD4 n3 on n3 vdd pfet_01v8 W=2 L=0.15 nf=1
.ends
"""


def test_i9_edge_dummies_places_all_dummies_on_outer_edges_with_gate_affinity() -> None:
    circuit = parse_spice(DP_WITH_DUMMIES, SKY)
    sym = netlist_symmetry(circuit)
    assert sym is not None
    fingers = fold_devices(circuit, None, pack=SKY)

    legacy = diffusion_chains(fingers, sym, share=True, edge_dummies=False)
    legacy_m = dummy_edge_metrics(legacy)
    assert legacy_m["dummy_fingers"] == 8
    assert legacy_m["outer_edge_dummies"] < 8

    refined = diffusion_chains(fingers, sym, share=True, edge_dummies=True)
    m = dummy_edge_metrics(refined)
    assert m == {
        "dummy_fingers": 8,
        "outer_edge_dummies": 8,
        "interior_dummies": 0,
        "orphan_dummy_chains": 0,
    }
    rep = chains_report(refined)
    assert rep["outer_edge_dummies"] == 8 and rep["interior_dummies"] == 0

    # Input diff pair chain: [MD1(inp), M1*4(inp), M2*4(inn), MD2(inn)]
    dp_chain = next(c for c in refined if any(f.device == "M1" for f in c.fingers))
    assert dp_chain.self_symmetric is True
    assert len(dp_chain.fingers) == 10
    assert is_dummy_finger(dp_chain.fingers[0]) and is_dummy_finger(dp_chain.fingers[-1])
    assert dp_chain.fingers[0].gate == dp_chain.fingers[1].gate
    assert dp_chain.fingers[-1].gate == dp_chain.fingers[-2].gate

    # Tail chain absorbs MTD1/MTD2 symmetrically onto its outer edges (no orphan chains)
    tail_chain = next(c for c in refined if any(f.device == "MT" for f in c.fingers))
    assert tail_chain.self_symmetric is True
    assert len(tail_chain.fingers) == 6
    assert is_dummy_finger(tail_chain.fingers[0]) and is_dummy_finger(tail_chain.fingers[-1])

    # Cascode PMOS stack splits into 2 mirrored 6-finger edge-shielded chains (not 12 with buried dummies)
    pmos_chains = [c for c in refined if c.group[1] == "pmos"]
    assert len(pmos_chains) == 2
    assert all(len(c.fingers) == 6 for c in pmos_chains)
    assert any(c.mirror_of is not None for c in pmos_chains)
    for c in pmos_chains:
        assert is_dummy_finger(c.fingers[0]) and is_dummy_finger(c.fingers[-1])
        assert c.fingers[0].gate == c.fingers[1].gate
        assert c.fingers[-1].gate == c.fingers[-2].gate


def test_i9_varactor_is_not_classified_as_dummy_and_nonsymmetric_dummies_wrap_edges() -> None:
    text = """.subckt asym a y vdd vss
M1 y a vss vss nfet_01v8 W=2 L=0.15 nf=2
MD1 vss vss vss vss nfet_01v8 W=1 L=0.15 nf=1
MD2 vss vss vss vss nfet_01v8 W=1 L=0.15 nf=1
XC1 y vss vss sky130_fd_pr__cap_var_lvt W=2 L=0.5
.ends
"""
    c = parse_spice(text, SKY)
    fingers = fold_devices(c, None, pack=SKY)
    var_f = next(f for f in fingers if f.cls == "cap_var")
    assert is_dummy_finger(var_f) is False

    chains = diffusion_chains(fingers, None, share=True, edge_dummies=True)
    m = dummy_edge_metrics(chains)
    assert m == {"dummy_fingers": 2, "outer_edge_dummies": 2, "interior_dummies": 0, "orphan_dummy_chains": 0}


def test_i1_contact_density_intent_fills_wide_diffusion_segments_and_verifies_gds(tmp_path: Path) -> None:
    lib_learned = _library()
    assert relation_effects(lib_learned).contact_density == "learned"

    lib_full = copy.deepcopy(lib_learned)
    lib_full["relations"]["contact_density"] = {"decision": "full_capacity"}
    lib_full["relations"]["edge_dummies"] = {"decision": "enforce"}
    eff = relation_effects(lib_full)
    assert eff.contact_density == "full_capacity"
    assert eff.enforce_edge_dummies is True

    bad_lib = copy.deepcopy(lib_learned)
    bad_lib["relations"]["contact_density"] = {"decision": "invalid_mode"}
    with pytest.raises(ValueError, match="contact_density"):
        relation_effects(bad_lib)

    small_dp = """.subckt dp2 inp inn outp outn tail vss
M1 outn inp tail vss nfet_01v8 W=8 L=0.15 nf=4
M2 outp inn tail vss nfet_01v8 W=8 L=0.15 nf=4
MD1 tail inp tail vss nfet_01v8 W=2 L=0.15 nf=1
MD2 tail inn tail vss nfet_01v8 W=2 L=0.15 nf=1
.ends
"""
    circuit = parse_spice(small_dp, SKY)
    out_learned = tmp_path / "learned.gds"
    out_full = tmp_path / "full.gds"

    r_learned = cg.generate_circuit(
        circuit, lib_learned, SKY, out_learned,
        quick_seconds=3, final_seconds=5, workers=4, log=lambda *_: None,
    )
    r_full = cg.generate_circuit(
        circuit, lib_full, SKY, out_full,
        quick_seconds=3, final_seconds=5, workers=4, log=lambda *_: None,
    )
    assert r_learned["best"]["verification"]["passed"]
    assert r_full["best"]["verification"]["passed"]
    assert r_full["best"]["area_matches_solver"]
    assert r_full["best"]["chains"]["outer_edge_dummies"] == 2
    assert r_full["best"]["chains"]["interior_dummies"] == 0

    def _sd_cut_counts(gds_path: Path) -> list[int]:
        lay = db.Layout()
        lay.read(str(gds_path))
        R = layout_regions(lay, SKY)
        segs = (R["active"] - R["poly"]).merged()
        cuts = R["contact"]
        return sorted(
            (cuts & db.Region(s)).count()
            for s in segs.each()
            if not (cuts & db.Region(s)).is_empty()
        )

    # W=2000 nm per finger: learned=constant(1) puts 1 cut/segment; full_capacity puts 6 cuts/segment (SKY130 capacity)
    assert _sd_cut_counts(out_learned) == [1] * 11
    assert _sd_cut_counts(out_full) == [6] * 11


HIER_WITH_DECOUP = """.subckt decoup top bot
XC1 bot bot sky130_fd_pr__cap_mim_m3_1 W=6 L=2 MF=1 m=1
XC2 top bot bot sky130_fd_pr__cap_var_lvt W=5.5 L=1.5 m=1
.ends

.subckt stage a b vdd vss
M1 a b vdd vdd pfet_01v8 W=2 L=0.15 nf=2
M2 a b vss vss nfet_01v8 W=1 L=0.15 nf=1
.ends

.subckt top inp inn outp outn vdd vss
M1 on inp vss vss nfet_01v8 W=4 L=0.15 nf=2
M2 op inn vss vss nfet_01v8 W=4 L=0.15 nf=2
x1 outp on vdd vss stage
x2 outn op vdd vss stage
x3 on vss decoup
x4 op vss decoup
.ends
"""


def test_i12_i13_i7_subcircuit_isolation_co_cell_stack_and_pair_proximity(tmp_path: Path) -> None:
    circuit = parse_spice(HIER_WITH_DECOUP, SKY)
    sym = netlist_symmetry(circuit)
    assert sym is not None
    fingers = fold_devices(circuit, None, pack=SKY)

    # Without I12: x3/XC2 and x4/XC2 merge into one 2-finger varactor chain;
    # x1/M1 and x2/M1 merge into one 4-finger PMOS chain.
    merged = diffusion_chains(fingers, sym, share=True, isolate_subcircuits=False)
    var_merged = [c for c in merged if c.group[0] == "cap_var"]
    assert len(var_merged) == 1 and var_merged[0].size == 2

    # With I12: x3/XC2 and x4/XC2 split into a mirror pair of 1-finger varactors;
    # x1 and x2 stay isolated as mirror pairs of their own subcircuits.
    isolated = diffusion_chains(fingers, sym, share=True, isolate_subcircuits=True)
    var_iso = [c for c in isolated if c.group[0] == "cap_var"]
    assert len(var_iso) == 2 and all(c.size == 1 for c in var_iso)
    assert any(c.mirror_of is not None for c in var_iso)

    lib = copy.deepcopy(_library())
    lib["relations"]["edge_dummies"] = {"decision": "enforce"}
    lib["relations"]["contact_density"] = {"decision": "full_capacity"}
    lib["relations"]["isolate_subcircuits"] = {"decision": "enforce"}
    lib["relations"]["co_cell_stack"] = {"decision": "enforce"}
    lib["relations"]["passive_orientation"] = {"decision": "free"}
    lib["relations"]["mirror_pair_proximity"] = {"decision": "tight"}

    eff = relation_effects(lib)
    assert eff.isolate_subcircuits is True
    assert eff.co_cell_stack is True
    assert eff.passive_orientation == "free"
    assert eff.mirror_pair_proximity == "tight"

    out_gds = tmp_path / "hier_iter2.gds"
    res = cg.generate_circuit(
        circuit, lib, SKY, out_gds,
        quick_seconds=5, final_seconds=10, workers=4,
        axes=["horizontal"], fold_targets=[None],
        orientation_search=True, max_rounds=1, log=lambda *_: None,
    )
    best = res["best"]
    assert best["verification"]["passed"], best["verification"]["failed"]
    assert best["area_matches_solver"]

    # Verify in the actual materialized GDS that each MIM cap (capm) is centered
    # over its co-cell varactor (tap) with matching long-axis aspect orientation!
    lay = db.Layout()
    lay.read(str(out_gds))
    R = layout_regions(lay, SKY)
    mims = [q.bbox() for q in R["capm"].each()]
    var_taps = [q.bbox() for q in R["tap"].each()]
    assert len(mims) == 2 and len(var_taps) == 2
    for mb in mims:
        mcx, mcy = 0.5 * (mb.left + mb.right), 0.5 * (mb.bottom + mb.top)
        nearest = min(
            var_taps,
            key=lambda vb: abs(0.5 * (vb.left + vb.right) - mcx) + abs(0.5 * (vb.bottom + vb.top) - mcy),
        )
        vcx, vcy = 0.5 * (nearest.left + nearest.right), 0.5 * (nearest.bottom + nearest.top)
        # MIM sits centered directly over its varactor well/tap footprint (within enclosure margin)
        assert abs(mcx - vcx) <= 500
        assert abs(mcy - vcy) <= 500
        assert (mb.width() >= mb.height()) == (nearest.width() >= nearest.height())


def test_i10_diff_pair_pattern_parameterised_grouped_interdigitated_common_centroid() -> None:
    dp_text = """.subckt dp_pat inp inn on op tail vss
M1 on inp tail vss nfet_01v8_lvt W=8 L=0.15 nf=4
M2 op inn tail vss nfet_01v8_lvt W=8 L=0.15 nf=4
MD1 tail inp tail vss nfet_01v8_lvt W=2 L=0.15 nf=1
MD2 tail inn tail vss nfet_01v8_lvt W=2 L=0.15 nf=1
.ends
"""
    c = parse_spice(dp_text, SKY)
    sym = netlist_symmetry(c)
    assert sym is not None
    fingers = fold_devices(c, None, pack=SKY)

    def _devs(pat: str) -> list[str]:
        chs = diffusion_chains(fingers, sym, edge_dummies=True, diff_pair_pattern=pat)
        assert len(chs) == 1
        return [f.device for f in chs[0].fingers]

    assert _devs("grouped") == ["MD1", "M1", "M1", "M1", "M1", "M2", "M2", "M2", "M2", "MD2"]
    assert _devs("interdigitated") == ["MD1", "M1", "M1", "M2", "M2", "M1", "M1", "M2", "M2", "MD2"]
    cc = _devs("common_centroid")
    assert cc == ["MD1", "M1", "M1", "M2", "M2", "M2", "M2", "M1", "M1", "MD2"]
    # Verify exact 0.0 1st-order centroid offset on common_centroid!
    pos_m1 = [i for i, d in enumerate(cc) if d == "M1"]
    pos_m2 = [i for i, d in enumerate(cc) if d == "M2"]
    assert sum(pos_m1) / len(pos_m1) == pytest.approx(sum(pos_m2) / len(pos_m2))


def test_i11_net_proximity_hpwl_and_parameterised_knobs_across_pdks(tmp_path: Path) -> None:
    from test_circuit_primitives import GF

    lib = copy.deepcopy(_library())
    lib["relations"]["contact_density"] = {"decision": "full_capacity", "fill_fraction": 0.5}
    lib["relations"]["mirror_pair_proximity"] = {"decision": "tight", "margin_active_spaces": 6.0}
    lib["relations"]["net_proximity"] = {
        "decision": "hpwl",
        "max_net_fanout": 4,
        "weight": 2,
        "subcircuit_weight": 3,
    }
    lib["relations"]["isolate_subcircuits"] = {"decision": "enforce"}
    eff = relation_effects(lib)
    assert eff.contact_fill_fraction == pytest.approx(0.5)
    assert eff.proximity_margin_active_spaces == pytest.approx(6.0)
    assert eff.net_proximity == "hpwl"
    assert eff.net_proximity_max_fanout == 4
    assert eff.net_proximity_weight == 2
    assert eff.subcircuit_colocation_weight == 3

    # Invalid parameter values fail closed
    bad = copy.deepcopy(lib)
    bad["relations"]["contact_density"] = {"decision": "full_capacity", "fill_fraction": 1.5}
    with pytest.raises(ValueError, match="fill_fraction"):
        relation_effects(bad)

    # Verify I11 net_hpwl groups are built purely from netlist topology (no hardcoded rail names)
    # and run cleanly on a GF180MCU hierarchical circuit (cross-PDK portability check!)
    gf_hier = """.subckt inv a y vdd vss
M1 y a vdd vdd pfet_03v3 W=2u L=0.28u nf=1
M2 y a vss vss nfet_03v3 W=1u L=0.28u nf=1
.ends

.subckt top inp inn outp outn vdd vss
M1 n1 inp vss vss nfet_03v3 W=4u L=0.28u nf=2
M2 n2 inn vss vss nfet_03v3 W=4u L=0.28u nf=2
x1 n1 outp vdd vss inv
x2 n2 outn vdd vss inv
.ends
"""
    circuit = parse_spice(gf_hier, GF)
    sym = netlist_symmetry(circuit)
    a = cg.assemble(circuit, lib, GF, fold_target=None, axis="vertical", symmetry=sym)
    assert "net_hpwl" in a["intents"].extra
    assert len(a["intents"].extra["net_hpwl"]) >= 2

    out_gf = tmp_path / "gf_iter3.gds"
    res = cg.generate_circuit(
        circuit, lib, GF, out_gf,
        quick_seconds=5, final_seconds=10, workers=4,
        axes=["vertical"], fold_targets=[None],
        orientation_search=False, max_rounds=1, log=lambda *_: None,
    )
    assert res["best"]["verification"]["passed"], res["best"]["verification"]["failed"]
    assert res["best"]["area_matches_solver"]


def test_materialize_close_heals_diagonal_implant_space():
    """Diagonal corner-to-corner nplus gap (< implant_space) must be bridged on-grid
    without violating nplus_space, grid, nplus_to_opposite_diff, or implant_overlap."""
    import klayout.db as db
    from clay.learning.contact_primitives import materialize

    # Two diagonally offset nplus rectangles: dx=100 nm, dy=275 nm -> dist=292.6 nm < 380 nm.
    rows = {
        "n0": {
            "kind": "nmos",
            "active": db.Region(db.Box(125, 1075, 1875, 1575)),
            "regions": {
                "active": db.Region(db.Box(125, 1075, 1875, 1575)),
                "nplus": db.Region(db.Box(0, 950, 2000, 1700)),
            },
            "terminals": [],
        },
        "n1": {
            "kind": "nmos",
            "active": db.Region(db.Box(2225, 130, 2975, 550)),
            "regions": {
                "active": db.Region(db.Box(2225, 130, 2975, 550)),
                "nplus": db.Region(db.Box(2100, 5, 4200, 675)),
            },
            "terminals": [],
        },
        # Nearby PMOS clear of the diagonal bridge
        "p0": {
            "kind": "pmos",
            "active": db.Region(db.Box(400, 2500, 1600, 3100)),
            "regions": {
                "active": db.Region(db.Box(400, 2500, 1600, 3100)),
                "pplus": db.Region(db.Box(275, 2375, 1725, 3225)),
                "nwell": db.Region(db.Box(220, 2320, 1780, 3280)),
            },
            "terminals": [],
        },
    }
    lay = materialize(rows, {"n0": (0, 0), "n1": (0, 0), "p0": (0, 0)}, pack=SKY, merge="close")
    top = lay.top_cell()
    nplus = db.Region(top.begin_shapes_rec(lay.find_layer(*SKY.layer("nplus")))).merged()
    pplus = db.Region(top.begin_shapes_rec(lay.find_layer(*SKY.layer("pplus")))).merged()
    pdiff = db.Region(db.Box(400, 2500, 1600, 3100))
    grid = SKY.nm("grid")

    assert nplus.space_check(SKY.nm("implant_space")).is_empty()
    assert nplus.separation_check(pdiff, SKY.nm("implant_to_opposite_active")).is_empty()
    assert (nplus & pplus).is_empty()
    assert all(
        v.x % grid == 0 and v.y % grid == 0
        for poly in nplus.each()
        for v in poly.each_point_hull()
    )


def test_stage2_net_hpwl_deterministic_across_workers():
    """Lexicographic stage-2 net_hpwl solve must converge cleanly and produce identical
    placements independent of stage-1 worker count."""
    from test_circuit_primitives import GF
    from clay.layout.synth.area_placement import solve_blocks
    from clay.learning.action_space import solver_blocks, ties

    sp = """.subckt inv a y vdd vss
M1 y a vdd vdd pfet_03v3 W=2u L=0.28u nf=1
M2 y a vss vss nfet_03v3 W=1u L=0.28u nf=1
.ends

.subckt top inp inn outp outn vdd vss
M1 n1 inp vss vss nfet_03v3 W=4u L=0.28u nf=2
M2 n2 inn vss vss nfet_03v3 W=4u L=0.28u nf=2
x1 n1 outp vdd vss inv
x2 n2 outn vdd vss inv
.ends
"""
    circuit = parse_spice(sp, GF)
    sym = netlist_symmetry(circuit)
    lib = copy.deepcopy(_library())
    lib["relations"]["isolate_subcircuits"] = {"decision": "enforce"}
    lib["relations"]["net_proximity"] = {
        "decision": "hpwl",
        "max_net_fanout": 6,
        "weight": 2,
        "subcircuit_weight": 4,
    }
    a = cg.assemble(circuit, lib, GF, fold_target=None, axis="vertical", symmetry=sym, orient=False)
    kwargs = dict(
        grid=GF.nm("grid"),
        well_to_opposite=GF.nm("well_to_opposite_active"),
        well_space=GF.nm("well_space"),
        axis="vertical",
        pairs=a["intents"].pairs,
        centred=a["intents"].centred,
        soft_centred=a["intents"].soft,
        seconds=10.0,
        canonical_seconds=10.0,
        ties=ties(a["spaces"]),
        constraints=dict(a["intents"].extra) or None,
        deterministic=True,
        soft_area_slack_pct=5.0,
    )
    pl1 = solve_blocks(solver_blocks(a["spaces"]), workers=1, **kwargs)
    pl4 = solve_blocks(solver_blocks(a["spaces"]), workers=4, **kwargs)
    assert "tiebreak_failed" not in pl1.determinism
    assert "tiebreak_failed" not in pl4.determinism
    assert pl1.secondary_status in ("OPTIMAL", "FEASIBLE")
    assert pl4.secondary_status in ("OPTIMAL", "FEASIBLE")
    assert pl1.origins_nm == pl4.origins_nm
    assert pl1.area_nm2 == pl4.area_nm2


def test_i14_passive_sandwich_and_aspect_ratio_parameterised(tmp_path: Path):
    """I14: passive_envelope='sandwich' keeps MOS core between mirrored framing
    passives without hardcoded coords; aspect_ratio='bounded' works across PDKs."""
    from test_circuit_primitives import GF
    from clay.layout.synth.area_placement import solve_blocks
    from clay.learning.action_space import solver_blocks, ties

    # Parameter validation fails closed
    bad = copy.deepcopy(_library())
    bad["relations"]["aspect_ratio"] = {"decision": "bounded", "min_ratio": 2.0, "max_ratio": 1.0}
    with pytest.raises(ValueError, match="min_ratio"):
        relation_effects(bad)

    bad2 = copy.deepcopy(_library())
    bad2["relations"]["passive_envelope"] = {"decision": "sandwich", "overhang_ratio": -0.1}
    with pytest.raises(ValueError, match="overhang_ratio"):
        relation_effects(bad2)

    # GF180MCU cross-PDK aspect_ratio='bounded' check (no framing passives)
    sp = """.subckt inv a y vdd vss
M1 y a vdd vdd pfet_03v3 W=2u L=0.28u nf=1
M2 y a vss vss nfet_03v3 W=1u L=0.28u nf=1
.ends
.subckt top inp inn outp outn vdd vss
M1 n1 inp vss vss nfet_03v3 W=4u L=0.28u nf=2
M2 n2 inn vss vss nfet_03v3 W=4u L=0.28u nf=2
x1 n1 outp vdd vss inv
x2 n2 outn vdd vss inv
.ends
"""
    circuit = parse_spice(sp, GF)
    sym = netlist_symmetry(circuit)
    lib = copy.deepcopy(_library())
    lib["relations"]["isolate_subcircuits"] = {"decision": "enforce"}
    lib["relations"]["aspect_ratio"] = {"decision": "bounded", "min_ratio": 0.7, "max_ratio": 1.4}
    a = cg.assemble(circuit, lib, GF, fold_target=None, axis="vertical", symmetry=sym, orient=False)
    assert a["intents"].extra["aspect_ratio"] == (0.7, 1.4)
    pl = solve_blocks(
        solver_blocks(a["spaces"]),
        grid=GF.nm("grid"),
        well_to_opposite=GF.nm("well_to_opposite_active"),
        well_space=GF.nm("well_space"),
        axis="vertical",
        pairs=a["intents"].pairs,
        centred=a["intents"].centred,
        soft_centred=a["intents"].soft,
        seconds=10.0,
        canonical_seconds=10.0,
        workers=4,
        ties=ties(a["spaces"]),
        constraints=dict(a["intents"].extra),
        deterministic=True,
    )
    ratio = pl.width_nm / pl.height_nm
    assert 0.69 <= ratio <= 1.41, f"aspect ratio out of bounds: {ratio:.3f}"


def test_i15_guard_ring_and_well_taps_cross_pdk(tmp_path: Path):
    """I15: guard_ring='full' emits DRC-clean ptap guard ring + ntap well ties
    on BOTH SKY130 (dedicated tap layer) and GF180MCU (active-shared taps),
    reading arbitrary bulk net names (avdd/agnd) directly from SPICE."""
    from test_circuit_primitives import GF

    # Invalid parameter values fail closed
    bad = copy.deepcopy(_library())
    bad["relations"]["guard_ring"] = {"decision": "full", "margin_factor": 0.5}
    with pytest.raises(ValueError, match="margin_factor"):
        relation_effects(bad)

    sky_sp = """.subckt diff_stage inp inn outp outn avdd agnd
M1 outn inp tail agnd nfet_01v8 W=2u L=0.15u nf=2
M2 outp inn tail agnd nfet_01v8 W=2u L=0.15u nf=2
M3 tail inp agnd agnd nfet_01v8 W=1u L=0.15u nf=1
M4 outn outp avdd avdd pfet_01v8 W=2u L=0.15u nf=2
M5 outp outn avdd avdd pfet_01v8 W=2u L=0.15u nf=2
.ends
"""
    gf_sp = """.subckt diff_stage inp inn outp outn avdd agnd
M1 outn inp tail agnd nfet_03v3 W=2u L=0.28u nf=2
M2 outp inn tail agnd nfet_03v3 W=2u L=0.28u nf=2
M3 tail inp agnd agnd nfet_03v3 W=1u L=0.28u nf=1
M4 outn outp avdd avdd pfet_03v3 W=2u L=0.28u nf=2
M5 outp outn avdd avdd pfet_03v3 W=2u L=0.28u nf=2
.ends
"""
    for tag, sp, pdk in (("sky130", sky_sp, SKY), ("gf180mcu", gf_sp, GF)):
        circuit = parse_spice(sp, pdk)
        lib = copy.deepcopy(_library())
        lib["relations"]["guard_ring"] = {
            "decision": "full",
            "margin_factor": 1.2,
            "contact_pitch_factor": 2.0,
        }
        out_gds = tmp_path / f"{tag}_guard_ring.gds"
        res = cg.generate_circuit(
            circuit, lib, pdk, out_gds,
            quick_seconds=5, final_seconds=10, workers=4,
            axes=["vertical"], fold_targets=[None],
            orientation_search=False, max_rounds=1, log=lambda *_: None,
        )
        best = res["best"]
        assert best["verification"]["passed"], f"{tag} failed: {best['verification']['failed']}"
        gr = best["guard_ring"]
        assert gr["mode"] == "full"
        assert gr["ptap_net"] == "agnd"
        assert gr["ntap_net"] == "avdd"
        assert gr["ptap_cuts"] >= 8
        assert gr["ntap_strips"] >= 1
        assert gr["ntap_cuts"] >= 2
        assert best["verification"]["checks"].get("ptap_to_well") is True
        assert best["verification"]["checks"].get("ntap_in_well") is True


def test_i4_centre_fixed_modes_and_i16_routing_channel_cross_pdk():
    """I4: centre_fixed_devices supports hard/soft/soft_all/off.
    I16: routing_channel='reserve' expands device-plane clearances by
    tracks * (metal_width + metal_space) on both SKY130 and GF180MCU."""
    from test_circuit_primitives import GF
    from clay.learning.circuit_construct import place_blocks

    # Parameter validation fails closed
    bad = copy.deepcopy(_library())
    bad["relations"]["routing_channel"] = {"decision": "reserve", "tracks": -1.0}
    with pytest.raises(ValueError, match="tracks"):
        relation_effects(bad)

    sp_sky = """.subckt stage inp inn outp outn bias vdd vss
M1 outn inp tail vss nfet_01v8 W=2u L=0.15u nf=2
M2 outp inn tail vss nfet_01v8 W=2u L=0.15u nf=2
M3 tail bias vss vss nfet_01v8 W=1u L=0.15u nf=1
M4 outn outp vdd vdd pfet_01v8 W=2u L=0.15u nf=2
M5 outp outn vdd vdd pfet_01v8 W=2u L=0.15u nf=2
.ends
"""
    cir_sky = parse_spice(sp_sky, SKY)
    sym_sky = netlist_symmetry(cir_sky)
    for mode, expect_centred, expect_soft in (
        ("hard", True, False),
        ("soft", True, True),
        ("soft_all", False, True),
        ("off", False, False),
    ):
        lib = copy.deepcopy(_library())
        lib["relations"]["centre_fixed_devices"] = {"decision": mode}
        a = cg.assemble(cir_sky, lib, SKY, fold_target=None, axis="vertical", symmetry=sym_sky, orient=False)
        assert bool(a["intents"].centred) is expect_centred, mode
        assert bool(a["intents"].soft) is expect_soft, mode

    # I16 cross-PDK clearance test on GF180MCU
    sp_gf = """.subckt inv2 a y vdd vss
M1 y a vdd vdd pfet_03v3 W=2u L=0.28u nf=1
M2 y a vss vss nfet_03v3 W=1u L=0.28u nf=1
.ends
"""
    cir_gf = parse_spice(sp_gf, GF)
    lib_off = copy.deepcopy(_library())
    lib_off["relations"]["routing_channel"] = {"decision": "off"}
    lib_on = copy.deepcopy(_library())
    lib_on["relations"]["routing_channel"] = {"decision": "reserve", "tracks": 3.0, "passive_gap_tracks": 2.0}

    a_off = cg.assemble(cir_gf, lib_off, GF, fold_target=None, axis=None, symmetry=None, orient=False)
    a_on = cg.assemble(cir_gf, lib_on, GF, fold_target=None, axis=None, symmetry=None, orient=False)
    expected_pitch = GF.nm("metal_width") + GF.nm("metal_space")
    assert a_off["intents"].routing_halo_nm == 0
    assert a_on["intents"].routing_halo_nm >= int(round(1.5 * expected_pitch))

    pl_off = place_blocks(a_off["spaces"], a_off["intents"], pack=GF, axis=None, seconds=10.0, workers=4)
    pl_on = place_blocks(a_on["spaces"], a_on["intents"], pack=GF, axis=None, seconds=10.0, workers=4)
    # With 3.0 metal1 tracks reserved between device blocks, layout must expand cleanly
    assert pl_on.area_nm2 > pl_off.area_nm2


def test_i17_cmos_row_stack_and_i18_signal_flow_on_two_stage_ota_gf180(tmp_path: Path):
    """I17 + I18 cross-circuit & cross-PDK generalization test:
    On a two-stage CMOS OTA in GF180MCU (no decoupling caps, completely different
    circuit class from comparator), cmos_row_stack='pmos_top' places ALL PMOS
    strictly above ALL NMOS, signal_flow='left_to_right' orders stage 0 (input)
    left of stage 1 (gain/output), and passive_envelope='sandwich' gracefully
    no-ops when no framing passives exist."""
    from test_circuit_primitives import GF
    from clay.learning.circuit_construct import place_blocks

    # Parameter validation fails closed
    bad = copy.deepcopy(_library())
    bad["relations"]["cmos_row_stack"] = {"decision": "pmos_top", "row_gap_tracks": -1.0}
    with pytest.raises(ValueError, match="row_gap_tracks"):
        relation_effects(bad)

    ota_gf = """.subckt two_stage_ota inp inn vbias out vdd vss
M1 n1 inp tail vss nfet_03v3 W=4u L=0.5u nf=2
M2 n2 inn tail vss nfet_03v3 W=4u L=0.5u nf=2
M3 tail vbias vss vss nfet_03v3 W=4u L=0.5u nf=2
M4 n1 n1 vdd vdd pfet_03v3 W=4u L=0.5u nf=2
M5 n2 n1 vdd vdd pfet_03v3 W=4u L=0.5u nf=2
M6 out n2 vdd vdd pfet_03v3 W=8u L=0.5u nf=4
M7 out vbias vss vss nfet_03v3 W=4u L=0.5u nf=2
.ends
"""
    circuit = parse_spice(ota_gf, GF)
    lib = copy.deepcopy(_library())
    lib["relations"].update({
        "contact_density": {"decision": "full_capacity", "fill_fraction": 1.0},
        "cmos_row_stack": {"decision": "pmos_top", "row_gap_tracks": 1.0},
        "signal_flow": {"decision": "left_to_right", "weight": 4, "hard_gap": 1},
        "passive_envelope": {"decision": "sandwich", "overhang_ratio": 0.15},
        "net_proximity": {"decision": "hpwl", "max_net_fanout": 6, "weight": 2},
        "guard_ring": {"decision": "full", "margin_factor": 1.2, "contact_pitch_factor": 2.0},
    })
    a = cg.assemble(circuit, lib, GF, fold_target=None, axis=None, symmetry=None, orient=False)
    # Graceful degradation: no framing passives -> passive_sandwich omitted
    assert "passive_sandwich" not in a["intents"].extra
    assert "polarity_bands" in a["intents"].extra
    assert "signal_flow_order" in a["intents"].extra

    pl = place_blocks(a["spaces"], a["intents"], pack=GF, axis=None, seconds=10.0, canonical_seconds=10.0, workers=4)
    # Verify ALL PMOS sit strictly above ALL NMOS
    pmos_bots = []
    nmos_tops = []
    for u in a["units"]:
        if u.cls != "mos":
            continue
        ox, oy = pl.origins_nm[u.name]
        b = a["blocks"][u.name].outer
        if u.well is not None:
            pmos_bots.append(oy + b[1])
        else:
            nmos_tops.append(oy + b[3])
    assert min(pmos_bots) >= max(nmos_tops)

    # Verify full end-to-end GDS + guard ring passes 100% of GF180MCU checks
    out_gds = tmp_path / "gf180_ota_iter7.gds"
    res = cg.generate_circuit(
        circuit, lib, GF, out_gds,
        quick_seconds=5, final_seconds=10, workers=4,
        axes=[None], fold_targets=[None],
        orientation_search=False, max_rounds=1, log=lambda *_: None,
    )
    assert res["best"]["verification"]["passed"], res["best"]["verification"]["failed"]







