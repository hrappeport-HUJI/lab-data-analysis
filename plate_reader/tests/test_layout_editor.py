"""The plate layout editor's model (plate_layout_editor.html, MODEL section), run in node.

Each test writes a short script that drives the model and prints JSON; the layouts it exports are then
checked with make_plate_map.build_blocks, the code that turns them into plate maps.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR / "scripts"))
sys.dont_write_bytecode = True

import make_plate_map

EDITOR = CODE_DIR / "plate_layout_editor.html"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def model_source():
    text = EDITOR.read_text(encoding="utf-8")
    start, end = text.index("// ==== MODEL START ===="), text.index("// ==== MODEL END ====")
    return text[start:end]


def run(body, **inputs):
    script = model_source() + "\nconst M = PlateModel;\nconst IN = " + json.dumps(inputs) + ";\n" + body
    done = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


# a cut-down readthrough plate: empty ring, blanks matched on dose, two doses
LAYOUT = {
    "plate": {"rows": 4, "cols": 6},
    "well_status": {"empty": ["A1:A6", "D1:D6"], "medium_control": ["B1", "B4"]},
    "traits": {
        "strain": {"intact": ["B2:B3", "B5:B6"], "tga": ["C1:C6"]},
        "dose": {"0": ["B1:C3"], "100": ["B4:C6"]},
    },
    "match_traits": ["dose"],
}


def test_a_layout_survives_opening_and_saving():
    out = run("console.log(JSON.stringify(M.exportLayout(M.importLayout(IN.layout))));", layout=LAYOUT)
    assert make_plate_map.build_blocks(out) == make_plate_map.build_blocks(LAYOUT)
    assert out["match_traits"] == ["dose"]
    assert out["well_status"]["medium_control"] == ["B1", "B4"]


def test_the_editor_block_keeps_names_and_order_without_bothering_the_plate_map():
    out = run("""
      const S = M.blankState(2, 3);
      const t = M.addTrait(S, 'aTc (ng/mL)');
      M.assign(S, t, '100', ['A1', 'A2', 'A3']);
      M.assign(S, t, '10', ['B1', 'B2', 'B3']);
      t.order = ['0', '10', '100'];
      const J = M.exportLayout(S);
      const back = M.exportLayout(M.importLayout(J));
      console.log(JSON.stringify({ J, back }));
    """)
    J = out["J"]
    assert list(J["traits"]) == ["atc_ng_per_ml"]
    assert list(J["traits"]["atc_ng_per_ml"]) == ["10", "100"]       # numbers sort as numbers
    assert J["editor"]["trait_names"] == {"atc_ng_per_ml": "aTc (ng/mL)"}
    assert J["editor"]["value_order"]["atc_ng_per_ml"] == ["0", "10", "100"]
    assert out["back"] == J
    make_plate_map.build_blocks(J)


def test_a_blank_needs_only_its_matched_traits_but_keeps_the_others():
    out = run("""
      const S = M.blankState(1, 3);
      const strain = M.addTrait(S, 'strain'), medium = M.addTrait(S, 'medium');
      M.assign(S, strain, 'wt', ['A1', 'A2', 'A3']);
      M.assign(S, medium, 'lb', ['A1', 'A2', 'A3']);
      M.setStatus(S, ['A3'], 'blank');
      S.match = [medium.id];
      const kept = M.exportLayout(S);
      M.assign(S, strain, null, ['A3']);
      const bare = M.exportLayout(S), ok = M.checks(S).bad.size === 0;
      M.assign(S, medium, null, ['A3']);
      console.log(JSON.stringify({ kept, bare, ok, bad: [...M.checks(S).bad] }));
    """)
    assert out["kept"]["traits"]["strain"] == {"wt": ["A1:A3"]}
    assert out["bare"]["traits"]["strain"] == {"wt": ["A1:A2"]}
    assert out["ok"] and out["bad"] == ["A3"]
    make_plate_map.build_blocks(out["kept"])
    make_plate_map.build_blocks(out["bare"])


def test_copy_then_paste_moves_status_and_values_together():
    out = run("""
      const S = M.importLayout(IN.layout);
      const k = M.copyCells(S, ['B1', 'B2', 'C1', 'C2']);
      M.setStatus(S, M.allWells(S).filter(w => w[0] === 'D'), 'empty');
      const res = M.pasteInto(S, k, ['C5']);
      console.log(JSON.stringify({ res, out: M.exportLayout(S) }));
    """, layout=LAYOUT)
    assert sorted(out["res"]["pasted"]) == ["C5", "C6", "D5", "D6"]
    blocks = make_plate_map.build_blocks(out["out"])[2]
    # B1 (a blank) lands on C5, B2 on C6, C1 and C2 on the emptied D5 and D6
    assert blocks["well_status"]["C5"] == "medium_control" and "C5" not in blocks["strain"]
    assert blocks["strain"]["C6"] == "intact" and blocks["strain"]["D5"] == blocks["strain"]["D6"] == "tga"
    assert blocks["dose"]["C5"] == blocks["dose"]["D6"] == 0


def test_paste_drops_what_falls_off_the_plate():
    out = run("""
      const S = M.importLayout(IN.layout);
      const res = M.pasteInto(S, M.copyCells(S, ['B1', 'B2', 'B3']), ['C5']);
      console.log(JSON.stringify(res));
    """, layout=LAYOUT)
    assert out["pasted"] == ["C5", "C6"] and out["dropped"] == 1


def test_a_selection_a_whole_multiple_of_the_block_is_filled_by_repeating_it():
    out = run("""
      const S = M.blankState(4, 6);
      const t = M.addTrait(S, 'strain');
      M.assign(S, t, 'a', ['A1']); M.assign(S, t, 'b', ['A2']);
      const k = M.copyCells(S, ['A1', 'A2']);
      const target = []; for (let r = 1; r < 4; r++) for (let c = 0; c < 6; c++) target.push(M.wid(r, c));
      const res = M.pasteInto(S, k, target);
      console.log(JSON.stringify({ copies: res.copies, out: M.exportLayout(S) }));
    """)
    assert out["copies"] == 9
    assert out["out"]["traits"]["strain"] == {"a": ["A1:D1", "B3:D3", "B5:D5"], "b": ["A2:D2", "B4:D4", "B6:D6"]}


def test_transpose_and_mirror():
    out = run("""
      const S = M.blankState(3, 3);
      const t = M.addTrait(S, 'x');
      M.assign(S, t, '1', ['A1']); M.assign(S, t, '2', ['A2']); M.assign(S, t, '3', ['A3']);
      const k = M.copyCells(S, ['A1', 'A2', 'A3']);
      const read = (k, at) => { const T = M.blankState(3, 3); M.pasteAt(T, k, at[0], at[1]);
        const tt = T.traits[0]; return M.allWells(T).map(w => M.valOf(T, tt, w) || '.').join(''); };
      console.log(JSON.stringify({ t: read(M.transpose(k), [0, 0]), h: read(M.flipH(k), [0, 0]),
                                   v: read(M.flipV(M.transpose(k)), [0, 0]) }));
    """)
    assert out["t"] == "1..2..3.."
    assert out["h"] == "321......"
    assert out["v"] == "3..2..1.."


def test_making_a_well_empty_clears_its_values():
    out = run("""
      const S = M.importLayout(IN.layout);
      M.setStatus(S, ['C1'], 'empty');
      console.log(JSON.stringify(M.exportLayout(S)));
    """, layout=LAYOUT)
    blocks = make_plate_map.build_blocks(out)[2]
    assert blocks["well_status"]["C1"] == "empty"
    assert "C1" not in blocks["strain"] and "C1" not in blocks["dose"]


def test_checks_name_the_wells_that_would_break_the_plate_map():
    out = run("""
      const S = M.importLayout(IN.layout);
      const t = S.traits.find(x => x.key === 'strain');
      M.assign(S, t, null, ['C2']);
      const { issues, bad } = M.checks(S);
      console.log(JSON.stringify({ issues, bad: [...bad] }));
    """, layout=LAYOUT)
    assert out["bad"] == ["C2"]
    assert any(i["lv"] == "bad" and i["wells"] == ["C2"] for i in out["issues"])


def test_trait_names_become_safe_keys():
    out = run("console.log(JSON.stringify(['aTc (ng/mL)', 'Glucose %', 'well', '  Bio rep '].map(M.slug)));")
    assert out == ["atc_ng_per_ml", "glucose_pct", "well", "bio_rep"]
    out = run("const S = M.blankState(2, 2); console.log(JSON.stringify([M.addTrait(S, 'well').key, M.addTrait(S, 'strain').key, M.addTrait(S, 'Strain').key]));")
    assert out == ["well_2", "strain", "strain_2"]
