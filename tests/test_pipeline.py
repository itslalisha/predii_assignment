"""Unit tests. Run with:  python -m pytest -q"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from specx.chunk import Chunk
from specx.clean import clean_page
from specx.extract import RawPage
from specx.extractor import Extractor, detect_spec_types
from specx.llm import OllamaLLM, parse_json_loose
from specx.retrieve import tokenize
from specx.rules import parse_chunk


def make_chunk(text, section_id="206-03", title="Torque Specifications"):
    return Chunk("T-00", "T", section_id, "Front Disc Brake", "SPECIFICATIONS", title, [1], text)


TORQUE_TABLE = """Description Nm lb-ft lb-in
Brake caliper anchor plate bolts 250 184 —
Brake caliper flow bolt 35 26 —
Brake disc shield bolts 18 — 159
Brake flexible hose bracket-to-wheel knuckle bolt
30 22 —"""


# ------------------------------------------------------------------ cleaning
def test_clean_page_moves_headers_into_metadata():
    raw = RawPage(1, "Toe Adjustment\nSECTION 204-00: Suspension System — General Information 2014 F-150 Workshop Manual\n"
                     "GENERAL PROCEDURES Procedure revision date: 10/25/2013\nz Tighten the nut.\n"
                     "2014 F-150 Workshop Manual Page 1 sur 3\n"
                     "file:///C:/TSO/tsocache/VDTOM2_10764/SE2~us~en~file=SE240006.HTM~gen~ref.HT... 2014-03-01")
    p = clean_page(raw)
    assert p.section_id == "204-00"
    assert p.doc_type == "GENERAL PROCEDURES"
    assert p.doc_id == "SE240006"
    assert p.lines == ["Toe Adjustment", "- Tighten the nut."]


# ------------------------------------------------------------------ rules
def test_torque_table_rows_including_wrapped_row():
    res = {r.component: r for r in parse_chunk(make_chunk(TORQUE_TABLE))}
    assert res["Brake caliper flow bolt"].value == "35"
    assert res["Brake caliper flow bolt"].secondary_value == "26"
    assert res["Brake disc shield bolts"].secondary_unit == "lb-in"
    assert res["Brake flexible hose bracket-to-wheel knuckle bolt"].value == "30"


def test_inline_torque_resolves_generic_component():
    text = ("Install the 2 new stabilizer bar link lower nuts.\n- Tighten the nuts to 80 Nm (59 lb-ft).\n"
            "Tighten the tie-rod end jam nut(s) to 103 Nm (76 lb-ft).")
    res = parse_chunk(make_chunk(text, title="Procedure"))
    comps = {r.component: r.value for r in res}
    assert comps["stabilizer bar link lower nuts"] == "80"
    assert comps["tie-rod end jam nut(s)"] == "103"


def test_material_table_capacity_and_part_number():
    text = """Item Specification Fill
Capacity
Motorcraft® SAE 80W-90
Premium Rear Axle Lubricant
XY-80W90-QL (US); CXY80W90-1L (Canada)
WSP-M2C197-
A
1.66L
(3.5 pt)
Additive Friction Modifier
XL-3 (US); CXL-3 (Canada)
EST-M2C118-A 4.0 oz"""
    res = parse_chunk(make_chunk(text, section_id="205-03", title="General Specifications"))
    caps = {(r.component, r.value, r.unit) for r in res if r.spec_type == "Fill Capacity"}
    assert ("Motorcraft® SAE 80W-90 Premium Rear Axle Lubricant", "1.66", "L") in caps
    assert ("Additive Friction Modifier", "4.0", "oz") in caps
    parts = [r.value for r in res if r.spec_type == "Part Number"]
    assert any(p.startswith("XY-80W90-QL") for p in parts)


# ------------------------------------------------------------------ query analysis
def test_tokenize_splits_compounds_and_stems():
    toks = tokenize("Tie-rod end nuts on the 9.75-inch axle")
    assert {"tie-rod", "tie", "rod", "nut", "9.75", "inch"} <= set(toks)


def test_detect_spec_types():
    assert detect_spec_types("Torque for brake caliper bolts") == {"Torque"}
    assert "Fill Capacity" in detect_spec_types("rear axle fill capacity")


# ------------------------------------------------------------------ LLM path (mocked)
class FakeLLM:
    def __init__(self, payload):
        self.payload = payload
        self.prompt = None

    def generate(self, system, user):
        self.prompt = user
        return json.dumps(self.payload)


def test_llm_answers_are_grounded_and_hallucinations_dropped():
    chunk = make_chunk(TORQUE_TABLE)
    llm = FakeLLM({"results": [
        {"component": "Brake caliper flow bolt", "spec_type": "Torque", "value": "35", "unit": "Nm",
         "secondary_value": "26", "secondary_unit": "lb-ft", "source": 1},
        {"component": "Brake caliper guide pin bolt", "spec_type": "Torque", "value": "42", "unit": "Nm", "source": 1},
    ]})
    res = Extractor(llm, hybrid=False).extract("Torque for brake caliper bolts", [(chunk, 1.0)])
    assert [r.value for r in res] == ["35"]          # 42 is not in the text -> dropped
    assert res[0].verified and res[0].evidence == "Brake caliper flow bolt 35 26 —"
    assert "Excerpt [1] [206-03 Front Disc Brake" in llm.prompt

    keep = Extractor(llm, keep_unverified=True, hybrid=False).extract("Torque for brake caliper bolts", [(chunk, 1.0)])
    assert {r.value: r.verified for r in keep} == {"35": True, "42": False}


SPEC_TABLE = """Description Nm lb-ft lb-in
Brake master cylinder nuts 25 18 —
Lower ball joint nut 175 129 —
Shock rod nut 55 41 —
Wheel speed sensor bolt 18 — 159"""


def test_value_elsewhere_in_text_is_not_enough():
    # observed with Qwen2.5-1.5B: an unrelated component whose number happens to appear in another row
    chunk = make_chunk("Description Nm lb-ft lb-in\nBrake master cylinder nuts 25 18 —")
    llm = FakeLLM({"results": [{"component": "Wheel speed sensor bolt", "spec_type": "Torque",
                                "value": "18", "unit": "Nm", "source": 1}]})
    assert Extractor(llm, hybrid=False).extract("Torque for wheel speed sensor bolt", [(chunk, 1.0)]) == []


def test_hybrid_keeps_rule_answer_when_llm_picks_wrong_row():
    chunk = make_chunk(SPEC_TABLE, "204-01A", "Torque Specifications")
    llm = FakeLLM({"results": [{"component": "Shock rod nut", "spec_type": "Torque", "value": "55", "unit": "Nm",
                                "source": 1}]})
    res = Extractor(llm).extract("Lower ball joint nut torque", [(chunk, 1.0)])
    assert res[0].component == "Lower ball joint nut" and res[0].value == "175"


def test_llm_and_rules_agreeing_are_merged():
    chunk = make_chunk(SPEC_TABLE, "204-01A", "Torque Specifications")
    llm = FakeLLM({"results": [{"component": "Lower ball joint nut", "spec_type": "Torque", "value": "175 Nm",
                                "unit": "", "source": 1}]})
    res = Extractor(llm).extract("Lower ball joint nut torque", [(chunk, 1.0)])
    assert (res[0].value, res[0].unit, res[0].method, res[0].secondary_value) == ("175", "Nm", "llm+rules", "129")
    assert sum(r.value == "175" for r in res) == 1


def test_wrong_unit_for_spec_type_is_rejected():
    chunk = make_chunk("Rear Drive Axle — Ford 9.75-Inch Ring Gear\nrear axle lubricant", "205-02B", "Specs")
    llm = FakeLLM({"results": [{"component": "Rear axle lubricant capacity", "spec_type": "Fill Capacity",
                                "value": "9.75", "unit": "inch", "source": 1}]})
    assert Extractor(llm, hybrid=False).extract("rear axle lubricant capacity", [(chunk, 1.0)]) == []


def test_truncated_json_keeps_complete_entries():
    raw = '{"results": [{"component": "A", "value": "1"}, {"component": "B", "val'
    assert parse_json_loose(raw) == {"results": [{"component": "A", "value": "1"}]}


def test_parse_json_loose_handles_fences_and_prose():
    assert parse_json_loose('```json\n{"results": []}\n```') == {"results": []}
    assert parse_json_loose('Sure! Here it is: {"results": [1]} hope it helps') == {"results": [1]}


def test_ollama_client_against_mock_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["format"] == "json" and body["options"]["temperature"] == 0
            out = json.dumps({"message": {"content": '{"results": []}'}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = OllamaLLM("llama3.2:3b", f"http://127.0.0.1:{srv.server_port}")
        assert json.loads(llm.generate("sys", "user")) == {"results": []}
    finally:
        srv.shutdown()


def test_unreachable_llm_falls_back_to_rules():
    llm = OllamaLLM("x", "http://127.0.0.1:9", timeout=2)
    res = Extractor(llm).extract("Torque for brake caliper flow bolt", [(make_chunk(TORQUE_TABLE), 1.0)])
    assert res and res[0].value == "35" and res[0].method == "rules"


# ------------------------------------------------------------------ dense path (fake encoder, no download)
class FakeEncoder:
    """Bag-of-words hashing encoder: enough to exercise FAISS, RRF fusion and persistence offline."""

    def encode(self, texts, normalize_embeddings=True, **_):
        import numpy as np

        out = np.zeros((len(texts), 64), dtype="float32")
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, hash(tok) % 64] += 1
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def test_hybrid_retriever_with_dense_index(tmp_path, monkeypatch):
    from specx.retrieve import HybridRetriever

    chunks = [make_chunk(TORQUE_TABLE), make_chunk("Rear axle lubricant 2.84L (6.0 pt)", "205-02A", "Specs"),
              make_chunk("Wheel and tire runout inspection", "204-04", "Runout"),
              make_chunk("Parking brake cable adjustment", "206-05", "Adjustment")]
    monkeypatch.setattr(HybridRetriever, "_load_model", lambda self: setattr(self, "_model", FakeEncoder()) or self._model)
    r = HybridRetriever(chunks, "fake-model")
    assert r.build_dense() and r.has_dense
    assert r.search("brake caliper torque", k=1)[0][0].section_id == "206-03"

    r.save(tmp_path)
    r2 = HybridRetriever.load(tmp_path)
    assert r2.has_dense and r2.search("axle lubricant", k=1)[0][0].section_id == "205-02A"


def test_pdf_extraction_roundtrip(tmp_path):
    fitz = pytest.importorskip("fitz")
    from specx.extract import extract_pages

    doc = fitz.open()
    for line in ["Brake caliper flow bolt 35 26", "Halfshaft nut 40 30"]:
        doc.new_page().insert_text((72, 72), line)
    pdf = tmp_path / "m.pdf"
    doc.save(pdf)
    pages = extract_pages(pdf)
    assert len(pages) == 2 and "Halfshaft nut 40 30" in pages[1].text


def test_agreeing_llm_answer_with_odd_unit_is_not_lost():
    # observed with Qwen2.5-7B: twin with unit "N·m" / "" used to remove the rule result, then get filtered out
    chunk = make_chunk(SPEC_TABLE, "204-01A", "Torque Specifications")
    for unit in ("N·m", ""):
        llm = FakeLLM({"results": [{"component": "Lower ball joint nut", "spec_type": "Torque", "value": "175",
                                    "unit": unit, "source": 1}]})
        res = Extractor(llm).extract("Lower ball joint nut torque", [(chunk, 1.0)])
        assert (res[0].component, res[0].value, res[0].unit, res[0].method) == \
            ("Lower ball joint nut", "175", "Nm", "llm+rules")


def test_negated_variant_ranks_below_the_asked_variant():
    from specx.extractor import negation_penalty
    from specx.schema import SpecResult

    non = SpecResult("Rear axle lubricant", "Fill Capacity", "2.60", "L", notes="Non Traction-Lok equipped")
    tl = SpecResult("Rear axle lubricant", "Fill Capacity", "2.48", "L", notes="Traction-Lok equipped")
    q = "9.75-inch rear axle lubricant capacity with Traction-Lok"
    assert negation_penalty(q, non) > 0 and negation_penalty(q, tl) == 0
    q2 = "rear axle lubricant capacity, non traction-lok"
    assert negation_penalty(q2, tl) > 0 and negation_penalty(q2, non) == 0
