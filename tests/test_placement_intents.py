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

