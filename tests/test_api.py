from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import fake_embed


def client(settings):
    return TestClient(create_app(settings, embed_fn=fake_embed))

def test_pairs_carry_highlight_terms(with_chroma):
    j = client(with_chroma).post("/api/check", json={"drugs": ["warfarin", "Advil", "aspirin"]}).json()
    by = {frozenset((p["drug_a"], p["drug_b"])): p["highlight"] for p in j["pairs"]}
    wi = next(v for k, v in by.items() if any("Warfarin" in n for n in k) and "Ibuprofen" in k)
    assert {"warfarin", "ibuprofen", "advil", "nsaid"} <= set(wi)          # names, brands, class of the other drug
    assert wi == sorted(wi, key=len, reverse=True)                          # longest first, so phrases win
    ia = next(v for k, v in by.items() if "Ibuprofen" in k and any("Aspirin" in n for n in k))
    assert "nsaid" not in ia                                                # a class both drugs share is not a clue

def test_health_reports_readiness(settings):
    j = client(settings).get("/api/health").json()
    assert j["status"] == "ok" and j["database_ready"] is True


def test_check_explicit_drugs_without_vector_index(settings):
    r = client(settings).post("/api/check", json={"drugs": ["Coumadin", "Advil", "warfrin"]})
    assert r.status_code == 200
    j = r.json()
    assert [d["name"] for d in j["drugs"]] == ["Warfarin Sodium", "Ibuprofen"]
    assert j["unresolved"][0]["input"] == "warfrin"
    assert "Warfarin Sodium" in j["unresolved"][0]["suggestions"]
    assert j["pairs"][0]["severity"] == "major"
    assert j["overall_severity"] == "major"
    assert j["context_available"] is False  # chroma not built in this fixture
    assert "not medical advice" in j["disclaimer"].lower()


def test_check_free_text_with_context(with_chroma):
    r = client(with_chroma).post(
        "/api/check", json={"question": "Can I take Advil with warfarin and aspirin?"})
    j = r.json()
    assert len(j["drugs"]) == 3 and len(j["pairs"]) == 3
    assert j["context_available"] is True
    top = next(p for p in j["pairs"] if {p["drug_a"], p["drug_b"]} >= {"Warfarin Sodium", "Ibuprofen"})
    assert top["context"] and all(c["match_type"] in ("name", "class") for c in top["context"])
    assert set(j["drug_context"]) == {"Warfarin Sodium", "Ibuprofen", "Aspirin (acetylsalicylic acid)"}


def test_check_needs_two_drugs(settings):
    j = client(settings).post("/api/check", json={"drugs": ["warfarin"]}).json()
    assert j["pairs"] == [] and j["overall_severity"] == "none_recorded"
    assert any("two" in n for n in j["notes"])


def test_validation_and_missing_db(tmp_path):
    from app.config import Settings

    c = TestClient(create_app(Settings(index_dir=str(tmp_path / "nothing"))))
    assert c.post("/api/check", json={}).status_code == 422
    assert c.post("/api/check", json={"drugs": ["a", "b"]}).status_code == 503
    assert c.get("/api/health").json()["database_ready"] is False


def test_drug_search(settings):
    j = client(settings).get("/api/drugs/search", params={"q": "adv"}).json()
    assert j == ["Ibuprofen"]


def test_unrecognized_words_are_reported_not_silently_dropped(settings):
    j = client(settings).post(
        "/api/check", json={"question": "Can I take Zyrtec with warfarin and Advil?"}).json()
    assert [d["name"] for d in j["drugs"]] == ["Warfarin Sodium", "Ibuprofen"]
    bad = [u for u in j["unresolved"] if u["reason"] == "unrecognized"]
    assert [u["input"] for u in bad] == ["zyrtec"]
    assert any("zyrtec" in n for n in j["notes"])
