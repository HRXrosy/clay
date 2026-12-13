"""Guard-ring well ownership and post-materialization area selection."""
from pathlib import Path
import sys

import klayout.db as db
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_circuit_primitives import _library, SKY, GF
from clay.decision.core import coordinate
from clay.learning import circuit_generate as cg
from clay.learning.circuit_verify import verify_circuit_layout
from clay.learning.guard_ring import add_guard_ring
from clay.learning.netlist import parse_spice


def guarded_library():
    library = _library()
    library["relations"]["guard_ring"] = {
        "decision": "full", "margin_factor": 1.2, "contact_pitch_factor": 2.0,
    }
    return library


def generate(pack, spice, path, folds):
    return cg.generate_circuit(
        parse_spice(spice, pack), guarded_library(), pack, path, quick_seconds=3,
        final_seconds=5, workers=1, fold_targets=folds, max_rounds=1,
        orientation_search=True, log=lambda *_: None,
    )


@pytest.mark.parametrize("pack,model,length", [(SKY, "01v8", "0.15"), (GF, "03v3", "0.28")])
def test_ntap_label_matches_owning_well(pack, model, length, tmp_path):
    spice = f""".subckt two_wells a b y z vdd1 vdd2 vss
M1 y a vdd1 vdd1 pfet_{model} W=2u L={length}u nf=2
M2 z b vdd2 vdd2 pfet_{model} W=3u L={length}u nf=2
M3 y a vss vss nfet_{model} W=1u L={length}u nf=1
M4 z b vss vss nfet_{model} W=1u L={length}u nf=1
.ends
"""
    path = tmp_path / "dual.gds"
    best = generate(pack, spice, path, [None])["best"]
    assert best["verification"]["passed"]
    layout = db.Layout()
    layout.read(str(path))
    cell = layout.top_cell()
    wells = db.Region(cell.begin_shapes_rec(layout.layer(*pack.layer("nwell")))).merged()
    metal = cell.shapes(layout.layer(*pack.annotation_layers["metal1"]))
    labels = [s for s in metal.each() if s.is_text()]
    taps = best["guard_ring"]["ntap_boxes_nm"]
    assert wells.count() == 2 and taps
    assert best["verification"]["checks"]["ntap_bulk_labels"]
    assert best["guard_ring"]["ntap_net"] is None
    wells_nm = best["solver"]["wells_nm"]
    for coords, net in zip(taps, best["guard_ring"]["ntap_nets"], strict=True):
        tap = db.Box(*coords)
        owner, = [w for w in wells.each() if w.inside(tap.center())]
        expected, = [n for n, b in wells_nm.items() if owner.inside(db.Box(*b).center())]
        label, = [s for s in labels if tap.contains(db.Point(s.text.x, s.text.y))]
        assert label.text.string == net == expected

    circuit = parse_spice(spice, pack)
    with pytest.raises(ValueError, match="require placement wells_nm"):
        add_guard_ring(layout, circuit, pack)
    # A geometrically valid tap on the wrong body must fail readback.
    wrong = "vdd1" if expected == "vdd2" else "vdd2"
    label.text = db.Text(wrong, label.text.trans)
    report = verify_circuit_layout(layout, circuit, pack, wells_nm=wells_nm)
    assert "ntap_bulk_labels" in report["failed"]


@pytest.mark.parametrize("pack,model,length,pw,nw", [
    (SKY, "01v8", "0.15", 6, 3), (GF, "03v3", "0.28", 3, 2),
])
def test_pruning_preserves_final_area(pack, model, length, pw, nw, tmp_path):
    spice = f""".subckt inv a y vdd vss
M1 y a vdd vdd pfet_{model} W={pw}u L={length}u nf=1
M2 y a vss vss nfet_{model} W={nw}u L={length}u nf=1
.ends
"""
    folds = [None, 2000, 1000, 500]
    result = generate(pack, spice, tmp_path / "inv.gds", folds)
    best = result["best"]
    # Independent one-candidate calls cannot prune one fold against another.
    areas = {fold: generate(pack, spice, tmp_path / f"inv_{fold}.gds", [fold])["best"]["area_nm2"]
             for fold in folds}
    assert areas[2000] < areas[1000]
    assert best["area_nm2"] == min(areas.values())
    assert not best["area_matches_solver"]
    assert not result["decider"]["proven_optimal_in_model"]
    assert all(r["verified"] for r in result["decider"]["candidates"])

    coordinated = coordinate(
        parse_spice(spice, pack), guarded_library(), pack, tmp_path / "coordinated.gds",
        quick_seconds=3, final_seconds=5, workers=1, fold_targets=folds,
        search_symmetry=False, max_rounds=1, log=lambda *_: None,
    )
    assert coordinated["best"]["area_nm2"] == best["area_nm2"]
    assert not coordinated["coordinator"]["proven_optimal_in_scope"]


def test_single_ring_rejects_multiple_substrate_nets():
    circuit = parse_spice(""".subckt sub a b y z vss1 vss2
M1 y a vss1 vss1 nfet_01v8 W=1u L=0.15u
M2 z b vss2 vss2 nfet_01v8 W=1u L=0.15u
.ends
""", SKY)
    layout = db.Layout()
    layout.create_cell("sub")
    with pytest.raises(ValueError, match="multiple NMOS bulk nets"):
        add_guard_ring(layout, circuit, SKY, mode="ptap_ring")
