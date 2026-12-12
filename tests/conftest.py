import hashlib

import pytest

from app.config import Settings
from app.ingest.db import Store


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch):
    """Tests must not depend on the developer's real .env file or shell environment."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "LLM_TIMEOUT",
                 "LLM_MAX_PAIRS", "LLM_REASONING_EFFORT", "GROQ_API_KEY", "GROQ_MODEL",
                 "EMBEDDING_DEVICE", "EMBEDDING_MODEL", "INDEX_DIR", "DATA_DIR"):
        monkeypatch.delenv(name, raising=False)


def fake_embed(texts):
    """Deterministic bag-of-words hashing embedder (no model download needed)."""
    out = []
    for t in texts:
        v = [0.0] * 32
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 32] += 1.0
        out.append(v)
    return out


@pytest.fixture
def sample_db(tmp_path):
    """Small database mimicking real-data quirks: aliases, class-level label wording, duplicates."""
    path = tmp_path / "index" / "pharmacheck.db"
    with Store(path) as s:
        w = s.drug_id("Warfarin Sodium")
        i = s.drug_id("IBUPROFEN")                 # openFDA-style upper case
        a = s.drug_id("Acetylsalicylic acid")      # DDInter-style name
        assert s.drug_id("ASPIRIN") == a           # label-style name -> same drug
        m = s.drug_id("Metformin Hydrochloride")
        s.drug_id("Lithium")
        apap = s.drug_id("ACETAMINOPHEN")
        s.add_synonym(apap, "Tylenol Extra Strength", "brand")
        s.add_synonym(apap, "Aspirin Free Anacin", "brand")   # must not hijack the word "aspirin"
        s.add_synonym(w, "Coumadin", "brand")
        s.add_synonym(i, "Advil", "brand")
        s.add_synonym(i, "Motrin", "brand")
        s.add_class(w, "Vitamin K Antagonist [EPC]", "openfda")
        s.add_class(i, "Nonsteroidal Anti-inflammatory Drug [EPC]", "openfda")
        s.add_class(a, "Nonsteroidal Anti-inflammatory Drug [EPC]", "openfda")
        s.add_interaction(w, i, "ddinter", "Major")
        s.add_interaction(w, a, "ddinter", "Major")
        s.add_interaction(i, a, "ddinter", "Moderate")
        s.add_interaction(m, i, "ddinter", "Unknown")
        # warfarin label: one passage names only the CLASS ("NSAIDs"), one names aspirin,
        # one is generic and names neither
        s.add_section(w, "drug_interactions", "openfda",
                      "Concomitant use of NSAIDs increases the risk of bleeding.")
        s.add_section(w, "drug_interactions", "openfda",
                      "Antibiotics and antifungals may increase INR.")
        s.add_section(w, "warnings", "openfda",
                      "Aspirin and other antiplatelet agents increase bleeding risk with warfarin.")
        s.add_section(w, "drug_interactions", "openfda",
                      "7.3 Table: antiplatelet agents aspirin, clopidogrel increase bleeding risk.")
        s.add_section(w, "drug_interactions", "openfda",
                      "7.4 Table: antiplatelet agents aspirin, clopidogrel increase bleeding risk.")
        s.add_section(w, "warnings", "openfda",
                      "Tablets contain tartrazine, frequently seen in patients with aspirin hypersensitivity.")
        s.add_section(w, "mechanism_of_action", "openfda",
                      "Warfarin inhibits vitamin K epoxide reductase.")
        # ibuprofen label names warfarin; the same sentence also appears under another section
        s.add_section(i, "drug_interactions", "openfda",
                      "Warfarin: bleeding risk is increased with ibuprofen.")
        s.add_section(i, "warnings", "openfda",
                      "Warfarin: bleeding risk is increased with ibuprofen.")
        s.add_section(a, "ask_doctor_or_pharmacist", "openfda",
                      "Ask a doctor before use if you are taking a prescription drug "
                      "for anticoagulation (blood thinning) such as warfarin.")
        s.add_section(a, "warnings", "openfda",
                      "This product contains an NSAID, which may cause severe stomach bleeding.")
        s.add_section(a, "mechanism_of_action", "openfda",
                      "Aspirin irreversibly inhibits cyclooxygenase.")
    return path


@pytest.fixture
def settings(sample_db):
    return Settings(index_dir=str(sample_db.parent), groq_api_key="")


@pytest.fixture
def with_chroma(sample_db, settings):
    pytest.importorskip("chromadb")
    from app.ingest.vector_index import build_index

    with Store(sample_db) as s:
        build_index(s, settings.chroma_path, fake_embed, show_progress=False)
    return settings
