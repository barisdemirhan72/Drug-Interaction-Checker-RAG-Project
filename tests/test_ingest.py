import json
import zipfile

import pytest

from app.ingest.chunking import iter_chunks, split_text
from app.ingest.db import Store
from app.ingest.ddinter import ingest_ddinter
from app.ingest.drugbank import ingest_drugbank
from app.ingest.names import canonical
from app.ingest.openfda import ingest_openfda


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.db") as s:
        yield s


def test_canonical_names():
    assert canonical("Warfarin Sodium") == "warfarin"
    assert canonical("Metformin Hydrochloride") == "metformin"
    assert canonical("Ibuprofen (Oral)") == "ibuprofen"
    assert canonical("Potassium Chloride") == "potassium chloride"
    assert canonical("  ASPIRIN ") == "acetylsalicylic acid"
    assert canonical("Paracetamol") == "acetaminophen"
    assert canonical("") == ""


def test_ddinter_pairs_and_severity(store, tmp_path):
    f1 = tmp_path / "ddinter_downloads_code_B.csv"
    f1.write_text(
        "DDInterID_A,Drug_A,DDInterID_B,Drug_B,Level\n"
        "DDInter1,Warfarin,DDInter2,Ibuprofen,Major\n"
        "DDInter2,Ibuprofen,DDInter1,Warfarin,Moderate\n"  # reverse + lower severity
        "DDInter3,Metformin,DDInter4,Alcohol,Unknown\n",
        encoding="utf-8",
    )
    assert ingest_ddinter(store, [tmp_path]) == 3
    w, i = store.find_drug("warfarin"), store.find_drug("IBUPROFEN")
    rows = store.get_interactions(i["id"], w["id"])  # order must not matter
    assert len(rows) == 1 and rows[0]["severity"] == "major"
    # idempotent
    ingest_ddinter(store, [tmp_path])
    assert store.stats()["interactions_by_source"]["ddinter"] == 2


def test_ddinter_bad_columns(store, tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("foo,bar\n1,2\n")
    with pytest.raises(ValueError):
        ingest_ddinter(store, [f])


def _label(generic, brand, **sections):
    return {"openfda": {"generic_name": [generic], "substance_name": [generic.upper()],
                        "brand_name": [brand],
                        "pharm_class_epc": ["Vitamin K Antagonist [EPC]"]},
            **{k: [v] for k, v in sections.items()}}


def test_openfda_zip_and_filters(store, tmp_path):
    results = [
        _label("Warfarin Sodium", "Coumadin", drug_interactions="NSAIDs increase bleeding risk."),
        _label("Warfarin Sodium", "Jantoven", drug_interactions="NSAIDs increase bleeding risk."),
        {"openfda": {"substance_name": ["A", "B"]}, "drug_interactions": ["combo label"]},
    ]
    z = tmp_path / "drug-label-0001-of-0001.json.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("drug-label-0001-of-0001.json", json.dumps({"results": results}))
    out = ingest_openfda(store, [tmp_path])
    assert out["labels_read"] == 3 and out["labels_skipped"] == 1
    assert out["sections_added"] == 1  # duplicate text deduplicated
    assert store.find_drug("coumadin")["canonical"] == "warfarin"  # brand synonym
    assert store.find_drug("jantoven") is not None


def test_drugbank_ignores_nested_drug_elements(store, tmp_path):
    xml = """<?xml version="1.0"?>
<drugbank xmlns="http://www.drugbank.ca">
  <drug type="small molecule">
    <drugbank-id primary="true">DB00682</drugbank-id>
    <name>Warfarin</name>
    <mechanism-of-action>Inhibits vitamin K epoxide reductase.</mechanism-of-action>
    <synonyms><synonym language="english">Coumadin-like</synonym></synonyms>
    <drug-interactions>
      <drug-interaction><drugbank-id>DB01050</drugbank-id><name>Ibuprofen</name>
        <description>May increase bleeding risk.</description></drug-interaction>
    </drug-interactions>
    <pathways><pathway><drugs><drug><drugbank-id>DB99999</drugbank-id>
      <name>Nested Pathway Drug</name></drug></drugs></pathway></pathways>
  </drug>
</drugbank>"""
    f = tmp_path / "db.xml"
    f.write_text(xml)
    out = ingest_drugbank(store, f)
    assert out["drugs"] == 1
    assert store.find_drug("nested pathway drug") is None
    w, i = store.find_drug("warfarin"), store.find_drug("ibuprofen")
    assert store.get_interactions(w["id"], i["id"])[0]["description"].startswith("May increase")


def test_split_text_and_chunks(store):
    text = " ".join(f"Sentence number {n} about interactions." for n in range(80))
    parts = split_text(text, max_chars=300, overlap=60)
    assert len(parts) > 1 and all(len(p) <= 340 for p in parts)
    did = store.drug_id("Warfarin")
    store.add_section(did, "drug_interactions", "openfda", text)
    chunks = list(iter_chunks(store, max_chars=300))
    assert chunks[0].text.startswith("Drug: warfarin | Section: Drug interactions")
    assert chunks[0].metadata["drug"] == "warfarin"


def test_vector_index_with_fake_embedder(store, tmp_path):
    pytest.importorskip("chromadb")
    from app.ingest.vector_index import build_index

    did = store.drug_id("Warfarin")
    store.add_section(did, "drug_interactions", "openfda", "NSAIDs increase bleeding risk.")
    n = build_index(store, tmp_path / "chroma", lambda texts: [[1.0, 0.0, 0.0] for _ in texts])
    assert n == 1


def test_cli_end_to_end(tmp_path, capsys):
    from app.ingest.cli import main

    (tmp_path / "pairs.csv").write_text(
        "Drug_A,Drug_B,Level\nWarfarin,Ibuprofen,Major\n", encoding="utf-8")
    db = str(tmp_path / "cli.db")
    assert main(["--db", db, "ddinter", str(tmp_path / "pairs.csv")]) == 0
    assert main(["--db", db, "lookup", "Warfarin", "ibuprofen", "nonexistentdrug"]) == 0
    out = capsys.readouterr().out
    assert "Warfarin + Ibuprofen: major (ddinter)" in out
    assert "NOT FOUND" in out


def test_aliases_unify_sources_and_titlecase_display(store, tmp_path):
    (tmp_path / "p.csv").write_text("Drug_A,Drug_B,Level\nAcetylsalicylic acid,Warfarin,Major\n")
    ingest_ddinter(store, [tmp_path / "p.csv"])
    z = tmp_path / "labels.json"
    z.write_text(json.dumps({"results": [
        {"openfda": {"substance_name": ["ASPIRIN"], "brand_name": ["Bayer"]},
         "ask_doctor_or_pharmacist": ["Ask a doctor if taking a blood thinner."]}]}))
    ingest_openfda(store, [z])
    aspirin = store.find_drug("aspirin")
    assert aspirin["id"] == store.find_drug("acetylsalicylic acid")["id"]
    assert aspirin["display_name"] == "Aspirin (acetylsalicylic acid)"
    assert store.stats()["sections"]["openfda/ask_doctor_or_pharmacist"] == 1
    assert store.drug_id("IBUPROFEN") and store.find_drug("ibuprofen")["display_name"] == "Ibuprofen"


def test_openfda_stores_pharm_classes(store, tmp_path):
    z = tmp_path / "labels.json"
    z.write_text(json.dumps({"results": [_label("Warfarin Sodium", "Coumadin")]}))
    ingest_openfda(store, [z])
    rows = store.conn.execute("SELECT class_name FROM drug_classes").fetchall()
    assert [r[0] for r in rows] == ["vitamin k antagonist"]


def test_openfda_skips_combination_names(store, tmp_path):
    z = tmp_path / "labels.json"
    z.write_text(json.dumps({"results": [
        {"openfda": {"generic_name": ["Acetaminophen, Aspirin (NSAID), and Caffeine"]},
         "drug_interactions": ["combo"]},
        _label("Warfarin Sodium", "Coumadin", drug_interactions="x")]}))
    out = ingest_openfda(store, [z])
    assert out["skipped_combination"] == 1
    assert store.find_drug("acetaminophen, aspirin and caffeine") is None


def test_peek_unnamed(tmp_path):
    from app.ingest.openfda import peek_unnamed

    z = tmp_path / "labels.json"
    z.write_text(json.dumps({"results": [
        {"openfda": {}, "title": "Some product", "active_ingredient": ["Aspirin 325 mg"]},
        _label("Warfarin Sodium", "Coumadin")]}))
    out = peek_unnamed([z])
    assert len(out) == 1 and out[0]["active_ingredient"].startswith("Aspirin")
