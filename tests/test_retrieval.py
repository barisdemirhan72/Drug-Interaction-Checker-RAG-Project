import pytest

from app.ingest.db import Store
from app.retrieval.pairs import check_pairs, overall_severity
from app.retrieval.resolver import DrugResolver


@pytest.fixture
def resolver(sample_db):
    with Store(sample_db, readonly=True) as s:
        return DrugResolver.from_store(s)


def test_lookup_brand_salt_alias_and_case(resolver):
    assert resolver.lookup("Coumadin")[0].canonical == "warfarin"
    assert resolver.lookup("WARFARIN SODIUM")[0].canonical == "warfarin"
    assert resolver.lookup("metformin")[0].canonical == "metformin"
    assert resolver.lookup("nonsense") == []
    # aspirin and acetylsalicylic acid are one drug, with a friendly display name
    assert resolver.lookup("aspirin")[0].id == resolver.lookup("Acetylsalicylic acid")[0].id
    assert resolver.lookup("aspirin")[0].display == "Aspirin (acetylsalicylic acid)"
    assert resolver.lookup("Ibuprofen")[0].display == "Ibuprofen"  # not IBUPROFEN


def test_extract_from_sentence(resolver):
    matches, amb, unrec = resolver.extract(
        "Can a patient taking Coumadin safely take Advil, and what about aspirin?")
    assert [m.drug.canonical for m in matches] == ["warfarin", "ibuprofen", "acetylsalicylic acid"]
    assert not amb and not unrec


def test_extract_fuzzy_typo_flagged(resolver):
    matches, _, _ = resolver.extract("is ibuprofin ok with warfarin")
    by = {m.drug.canonical: m.method for m in matches}
    assert by == {"ibuprofen": "fuzzy", "warfarin": "exact"}


def test_extract_ignores_common_words(resolver):
    matches, _, unrec = resolver.extract("Can this patient take the tablets together with water?")
    assert matches == [] and unrec == []


def test_extract_dedupes(resolver):
    matches, _, _ = resolver.extract("warfarin, Coumadin and warfarin sodium")
    assert len(matches) == 1


def test_unrecognized_brand_and_drug_like_words_are_reported(resolver):
    _, _, unrec = resolver.extract("Can I take Zyrtec with warfarin?")
    assert unrec == ["zyrtec"]
    _, _, unrec = resolver.extract("is nifedipine ok with warfarin")
    assert unrec == ["nifedipine"]


def test_suggest_for_explicit_typo(resolver):
    assert "Warfarin Sodium" in resolver.suggest("warfrin")


def test_pairs_all_combinations_sorted(sample_db, resolver):
    drugs = [resolver.lookup(n)[0] for n in ("warfarin", "ibuprofen", "metformin")]
    with Store(sample_db, readonly=True) as s:
        findings = check_pairs(s, drugs)
    assert len(findings) == 3  # n choose 2
    assert findings[0].severity == "major"
    unrated = next(f for f in findings if {f.a.canonical, f.b.canonical} == {"metformin", "ibuprofen"})
    assert unrated.status == "recorded" and unrated.severity == "unknown"
    missing = next(f for f in findings if {f.a.canonical, f.b.canonical} == {"warfarin", "metformin"})
    assert missing.status == "not_recorded" and missing.severity is None
    assert overall_severity(findings) == "major"


def test_aspirin_pair_found_via_alias(sample_db, resolver):
    drugs = [resolver.lookup("warfarin")[0], resolver.lookup("aspirin")[0]]
    with Store(sample_db, readonly=True) as s:
        f = check_pairs(s, drugs)[0]
    assert f.status == "recorded" and f.severity == "major"


def test_overall_none_recorded(sample_db, resolver):
    drugs = [resolver.lookup(n)[0] for n in ("warfarin", "metformin")]
    with Store(sample_db, readonly=True) as s:
        assert overall_severity(check_pairs(s, drugs)) == "none_recorded"


def _retriever(settings):
    from app.retrieval.context import ContextRetriever
    from tests.conftest import fake_embed

    return ContextRetriever(settings.chroma_path, fake_embed)


def test_pair_context_only_returns_passages_that_mention_the_other_drug(with_chroma, resolver):
    ret = _retriever(with_chroma)
    w, i = resolver.lookup("warfarin")[0], resolver.lookup("ibuprofen")[0]
    chunks = ret.pair_context(w, i, k=5)
    assert chunks and all(c.mentions_other_drug for c in chunks)
    assert not any("INR" in c.text for c in chunks)             # generic passage excluded
    texts = [c.text.split("\n", 1)[1] for c in chunks]
    assert len(texts) == len(set(texts))                        # duplicates removed
    by_type = {c.match_type for c in chunks}
    assert by_type == {"name", "class"}                         # "NSAIDs" found via class terms
    assert chunks[0].match_type == "name" or chunks[1].match_type == "name"


def test_pair_context_via_alias_and_otc_section(with_chroma, resolver):
    ret = _retriever(with_chroma)
    w, a = resolver.lookup("warfarin")[0], resolver.lookup("aspirin")[0]
    chunks = ret.pair_context(w, a, k=5)
    sections = {c.section for c in chunks}
    assert "warnings" in sections                  # warfarin label names aspirin
    assert "ask_doctor_or_pharmacist" in sections  # aspirin OTC label names warfarin


def test_pair_context_empty_when_nothing_mentions(with_chroma, resolver):
    ret = _retriever(with_chroma)
    m, w = resolver.lookup("metformin")[0], resolver.lookup("warfarin")[0]
    assert ret.pair_context(m, w) == []


def test_drug_context_filters_by_drug(with_chroma, resolver):
    ret = _retriever(with_chroma)
    mech = ret.drug_context(resolver.lookup("warfarin")[0])
    assert mech and all(c.section == "mechanism_of_action" and c.drug == "warfarin" for c in mech)


def test_context_aliases_drop_marketing_words(tmp_path):
    from app.retrieval.resolver import _context_aliases

    out = _context_aliases([("acetaminophen", "generic"), ("tylenol", "brand"),
                            ("pain reliever", "brand"), ("relief", "brand"), ("aspirin free", "brand")])
    assert out == ("acetaminophen", "tylenol")


def test_brand_prefix_alias_and_no_hijack(resolver):
    # "Tylenol Extra Strength" is stored; the word "Tylenol" alone should now resolve
    assert resolver.lookup("tylenol")[0].canonical == "acetaminophen"
    matches, _, unrec = resolver.extract("is Tylenol ok with warfarin")
    assert {m.drug.canonical for m in matches} == {"acetaminophen", "warfarin"} and not unrec
    # "Aspirin Free Anacin" belongs to acetaminophen but must not steal the word "aspirin"
    assert resolver.lookup("aspirin")[0].canonical == "acetylsalicylic acid"
    assert len(resolver.lookup("aspirin")) == 1


def test_class_terms_cover_word_stems():
    from app.retrieval.classes import class_terms

    assert "anticoagul" in class_terms(["vitamin k antagonist"])


def test_pair_context_ranks_interaction_sections_first_and_drops_near_duplicates(with_chroma, resolver):
    ret = _retriever(with_chroma)
    w, a = resolver.lookup("warfarin")[0], resolver.lookup("aspirin")[0]
    chunks = ret.pair_context(w, a, k=5)
    assert chunks[0].section in ("drug_interactions", "ask_doctor_or_pharmacist")
    assert sum("clopidogrel" in c.text for c in chunks) == 1   # 7.3 / 7.4 copies collapsed


def test_incidental_mentions_and_shared_class_are_not_returned(with_chroma, resolver):
    ret = _retriever(with_chroma)
    w, a, i = (resolver.lookup(n)[0] for n in ("warfarin", "aspirin", "ibuprofen"))
    wa = ret.pair_context(w, a, k=6)
    assert not any("tartrazine" in c.text for c in wa)       # names aspirin, but not an interaction
    ai = ret.pair_context(a, i, k=6)
    assert not any("contains an NSAID" in c.text for c in ai)  # aspirin's label naming its own class


def test_curated_brands_resolve_to_generic():
    from app.retrieval.resolver import DrugRecord, DrugResolver

    r = DrugResolver([DrugRecord(1, "atorvastatin", "Atorvastatin"),
                      DrugRecord(2, "acetaminophen", "Acetaminophen (paracetamol)")], [])
    assert r.lookup("Lipitor")[0].canonical == "atorvastatin"
    assert r.extract("can I take Tylenol with Lipitor")[0][0].drug.canonical == "acetaminophen"
    assert r.lookup("Coumadin") == []  # warfarin not in this tiny database -> no bogus match


def test_class_matches_dropped_when_label_names_the_drug(with_chroma, resolver):
    ret = _retriever(with_chroma)
    w, a = resolver.lookup("warfarin")[0], resolver.lookup("aspirin")[0]
    assert all(c.match_type == "name" for c in ret.pair_context(w, a, k=6))
