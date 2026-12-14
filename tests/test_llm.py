import json
import re
from dataclasses import dataclass

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.client import ChatClient, LLMError
from app.llm.explain import explain_pair, quote_is_verbatim
from app.main import create_app
from tests.conftest import fake_embed


@dataclass
class Chunk:
    id: str
    drug: str
    section: str
    text: str


PASSAGE = "Warfarin: bleeding risk is increased when taken together with ibuprofen in many patients."


def chunk(text=PASSAGE):
    return Chunk("s1-0", "ibuprofen", "drug_interactions", f"Drug: ibuprofen | Section: x | Source: y\n{text}")


class FakeLLM:
    """Scripted stand-in for the model. `replies` is a list (used in order) or a function(user)."""

    def __init__(self, replies):
        self.replies, self.calls = replies, []

    def chat_json(self, system, user, max_tokens=700):
        self.calls.append(user)
        if callable(self.replies):
            return self.replies(user)
        r = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        if isinstance(r, Exception):
            raise r
        return r


def good(quote="bleeding risk is increased when taken together with ibuprofen", **kw):
    explanation = "The label says bleeding risk is increased when taken together with ibuprofen."
    return json.dumps({"addresses_pair": True, "explanation": explanation,
                       "mechanism": None, "management_notes": "Monitor closely.",
                       "quotes": [{"passage_id": "P1", "quote": quote}], **kw})


def quote_from_prompt(user: str) -> str:
    body = re.search(r"\[P1\][^\n]*\n(.+?)(?:\n\n|$)", user, re.DOTALL).group(1)
    return " ".join(body.split()[:8])


def smart_reply(user: str) -> str:
    quote = quote_from_prompt(user)
    return json.dumps({"addresses_pair": True, "explanation": f"The label says {quote}.",
                       "mechanism": None, "management_notes": None,
                       "quotes": [{"passage_id": "P1", "quote": quote}]})


# ---- grounding / verification -------------------------------------------------------
def test_verified_explanation_with_citation():
    e = explain_pair(FakeLLM([good()]), "Warfarin", "Ibuprofen", "major", [chunk()])
    assert e.status == "verified" and e.explanation
    assert e.citations[0].passage_id == "P1" and e.citations[0].drug == "ibuprofen"
    assert e.management_notes is None  # a claim without its own supporting quote is removed


def test_hallucinated_quote_is_withheld():
    e = explain_pair(FakeLLM([good(quote="this combination causes liver failure in all patients")]),
                     "Warfarin", "Ibuprofen", "major", [chunk()])
    assert e.status == "unverified" and e.explanation is None and e.citations == []


def test_partly_wrong_quotes_keep_only_verified_ones():
    reply = json.loads(good())
    reply["quotes"].append({"passage_id": "P1", "quote": "completely invented sentence about nothing at all"})
    e = explain_pair(FakeLLM([json.dumps(reply)]), "Warfarin", "Ibuprofen", "major", [chunk()])
    assert e.status == "verified" and len(e.citations) == 1 and any("dropped" in n for n in e.notes)


def test_not_addressed():
    e = explain_pair(FakeLLM([json.dumps({"addresses_pair": False, "explanation": "x", "quotes": []})]),
                     "Warfarin", "Ibuprofen", "major", [chunk()])
    assert e.status == "not_addressed" and "do not specifically address" in e.explanation


def test_no_passages_means_no_llm_call():
    llm = FakeLLM([good()])
    e = explain_pair(llm, "A", "B", "major", [])
    assert e.status == "no_evidence" and llm.calls == []


def test_unsafe_claim_contradicting_severity_is_withheld():
    reply = json.loads(good())
    reply["explanation"] = "This combination is safe to take together."
    e = explain_pair(FakeLLM([json.dumps(reply)]), "A", "B", "major", [chunk()])
    assert e.status == "unverified"


def test_invalid_json_retried_once_then_succeeds():
    llm = FakeLLM(["not json at all", good()])
    assert explain_pair(llm, "A", "B", "major", [chunk()]).status == "verified"
    assert len(llm.calls) == 2


def test_json_in_code_fence_is_accepted():
    assert explain_pair(FakeLLM(["```json\n" + good() + "\n```"]), "A", "B", "major",
                        [chunk()]).status == "verified"


def test_invalid_json_twice_is_unavailable():
    assert explain_pair(FakeLLM(["nope"]), "A", "B", "major", [chunk()]).status == "unavailable"


def test_llm_error_and_no_client():
    e = explain_pair(FakeLLM([LLMError("LLM request failed: HTTP 429")]), "A", "B", "major", [chunk()])
    assert e.status == "unavailable" and "429" in e.notes[0]
    assert explain_pair(None, "A", "B", "major", [chunk()]).status == "unavailable"


def test_quote_verification_rules():
    text = "Patients on \u201ccoumarin-type\u201d anticoagulants should be monitored \u2013 bleeding has been reported."
    assert quote_is_verbatim('patients on "coumarin-type" anticoagulants should be monitored', text)
    assert quote_is_verbatim("patients on coumarin-type anticoagulants ... bleeding has been reported", text)
    assert not quote_is_verbatim("too short", text)
    assert not quote_is_verbatim("anticoagulants should never be monitored at all", text)


# ---- HTTP client ----------------------------------------------------------------------
def _client(handler, key="k"):
    return ChatClient("https://llm.test/v1", key, "m1", transport=httpx.MockTransport(handler))


def test_chat_client_request_shape_and_parsing():
    seen = {}

    def handler(req):
        seen.update(path=req.url.path, auth=req.headers.get("authorization"), body=json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{\"ok\": true}"}}]})

    assert _client(handler).chat_json("sys", "usr") == '{"ok": true}'
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer k"
    b = seen["body"]
    assert b["model"] == "m1" and b["temperature"] == 0
    assert b["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in b["messages"]] == ["system", "user"]


def test_chat_client_no_key_no_auth_header_and_json_mode_fallback():
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append(body)
        assert req.headers.get("authorization") is None
        if "response_format" in body:
            return httpx.Response(400, text="response_format not supported")
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    assert _client(handler, key="").chat_json("s", "u") == "{}"
    assert len(calls) == 2 and "response_format" not in calls[1]


def test_chat_client_http_error_becomes_llm_error():
    with pytest.raises(LLMError, match="HTTP 500"):
        _client(lambda r: httpx.Response(500, text="boom")).chat_json("s", "u")


# ---- settings -------------------------------------------------------------------------
def make_settings(**kwargs) -> Settings:
    """Settings built only from the given values: ignores any real .env file."""
    return Settings(_env_file=None, **kwargs)


def test_default_groq_model_is_gpt_oss():
    assert make_settings().groq_model == "openai/gpt-oss-120b"


def test_groq_endpoint_uses_legacy_key_and_groq_model():
    s = make_settings(llm_provider="groq", groq_api_key="gsk", groq_model="some/model")
    assert s.llm_endpoint == ("https://api.groq.com/openai/v1", "gsk", "some/model")


def test_ollama_endpoint_is_local():
    base, key, model = make_settings(llm_provider="ollama", llm_model="llama3").llm_endpoint
    assert base == "http://localhost:11434/v1" and key == "" and model == "llama3"


def test_generic_llm_settings_override_groq_ones():
    s = make_settings(llm_provider="groq", groq_api_key="old", groq_model="old-model",
                      llm_api_key="new", llm_model="new-model", llm_base_url="http://proxy/v1")
    assert s.llm_endpoint == ("http://proxy/v1", "new", "new-model")


@pytest.mark.parametrize("kwargs, expected", [
    ({"llm_provider": "groq"}, False),                                          # no key
    ({"llm_provider": "groq", "groq_api_key": "k"}, True),
    ({"llm_provider": "groq", "llm_api_key": "k"}, True),
    ({"llm_provider": "openai", "llm_api_key": "k"}, False),                    # model required
    ({"llm_provider": "openai", "llm_model": "m"}, False),                      # key required
    ({"llm_provider": "openai", "llm_api_key": "k", "llm_model": "m"}, True),
    ({"llm_provider": "ollama", "llm_model": "llama3"}, True),                  # local: no key needed
    ({"llm_provider": "ollama"}, False),                                        # model required
    ({"llm_provider": "custom", "llm_base_url": "http://x/v1", "llm_model": "m"}, False),
    ({"llm_provider": "custom", "llm_base_url": "http://x/v1", "llm_api_key": "k",
      "llm_model": "m"}, True),
    ({"llm_provider": "custom", "llm_base_url": "http://localhost:8080/v1",
      "llm_model": "m"}, True),                                                 # local: no key needed
    ({"llm_provider": "custom", "llm_api_key": "k", "llm_model": "m"}, False),  # base URL required
    ({"llm_provider": "nonsense", "llm_api_key": "k", "llm_model": "m"}, False),
])
def test_llm_configured_matrix(kwargs, expected):
    assert make_settings(**kwargs).llm_configured is expected


# ---- API ------------------------------------------------------------------------------
def api(settings, llm):
    return TestClient(create_app(settings, embed_fn=fake_embed, llm_client=llm))


def test_analyze_adds_verified_explanations(with_chroma):
    llm = FakeLLM(smart_reply)
    j = api(with_chroma, llm).post(
        "/api/analyze", json={"drugs": ["warfarin", "ibuprofen", "metformin"]}).json()
    assert j["llm_available"] is True and "3 pairs checked" in j["summary"]
    by = {(p["drug_a"], p["drug_b"]): p for p in j["pairs"]}
    wi = next(p for k, p in by.items() if set(k) == {"Warfarin Sodium", "Ibuprofen"})
    assert wi["explanation"]["status"] == "verified" and wi["explanation"]["citations"]
    wm = next(p for k, p in by.items() if set(k) == {"Warfarin Sodium", "Metformin Hydrochloride"})
    assert wm["explanation"]["status"] == "no_evidence"      # nothing retrieved -> no LLM guess
    assert all("severity" not in c for c in wi["explanation"]["citations"])  # LLM never sets severity


def test_analyze_without_llm_still_returns_evidence(with_chroma):
    j = api(with_chroma, None).post("/api/analyze", json={"drugs": ["warfarin", "ibuprofen"]}).json()
    assert j["llm_available"] is False
    p = j["pairs"][0]
    assert p["severity"] == "major" and p["context"]
    assert p["explanation"]["status"] == "unavailable"


def test_analyze_limits_explained_pairs(with_chroma):
    s = with_chroma.model_copy(update={"llm_max_pairs": 1})
    llm = FakeLLM(smart_reply)
    j = api(s, llm).post("/api/analyze", json={"drugs": ["warfarin", "ibuprofen", "aspirin"]}).json()
    statuses = [p["explanation"]["status"] for p in j["pairs"]]
    # worst pair explained; second pair has passages but is over the limit; third has no passages
    assert sorted(statuses) == ["no_evidence", "unavailable", "verified"]
    assert len(llm.calls) == 1


def test_stream_sends_evidence_first_then_explanations_then_done(with_chroma):
    c = api(with_chroma, FakeLLM(smart_reply))
    events = []
    with c.stream("POST", "/api/analyze/stream",
                  json={"drugs": ["warfarin", "ibuprofen", "aspirin"]}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        name = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
    names = [n for n, _ in events]
    assert names[0] == "evidence" and names[-1] == "done"
    assert names.count("explanation") == 3
    assert events[0][1]["pairs"][0]["explanation"] is None        # evidence arrives un-explained
    assert {d["pair_index"] for n, d in events if n == "explanation"} == {0, 1, 2}


def test_stream_missing_index_is_503(tmp_path):
    c = TestClient(create_app(Settings(index_dir=str(tmp_path / "none")), llm_client=None))
    assert c.post("/api/analyze/stream", json={"drugs": ["a", "b"]}).status_code == 503
    assert c.post("/api/analyze", json={"drugs": ["a", "b"]}).status_code == 503


def test_empty_embedding_device_in_env_means_auto(monkeypatch):
    monkeypatch.setenv("EMBEDDING_DEVICE", "")
    assert Settings().embedding_device is None
    monkeypatch.setenv("EMBEDDING_DEVICE", "cuda")
    assert Settings().embedding_device == "cuda"


def test_http_error_includes_provider_message():
    body = {"error": {"message": "The model `x` has been decommissioned."}}
    with pytest.raises(LLMError, match="decommissioned"):
        _client(lambda r: httpx.Response(400, json=body)).chat_json("s", "u")


def test_reasoning_effort_sent_and_json_mode_400_retries_without_it():
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "Failed to generate JSON."}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    c = ChatClient("https://llm.test/v1", "k", "openai/gpt-oss-120b",
                   transport=httpx.MockTransport(handler), reasoning_effort="low")
    assert c.chat_json("s", "u") == "{}"
    assert calls[0]["reasoning_effort"] == "low" and calls[0]["max_tokens"] >= 2000
    assert "response_format" not in calls[1] and calls[1]["reasoning_effort"] == "low"


def test_make_client_defaults_low_effort_for_gpt_oss():
    from app.llm.client import make_client

    s = Settings(llm_provider="groq", groq_api_key="k", groq_model="openai/gpt-oss-120b")
    assert make_client(s).reasoning_effort == "low"
    s2 = Settings(llm_provider="groq", groq_api_key="k", groq_model="llama-3.3-70b-versatile")
    assert make_client(s2).reasoning_effort == ""


def test_mechanism_without_supporting_quote_is_removed():
    # the model speculates about a mechanism (as it did on real data): plain string, or bad quote
    for bad in ("likely by affecting hepatic metabolism",
                {"text": "likely hepatic metabolism", "quote": "this sentence is not in any passage here"}):
        e = explain_pair(FakeLLM([good(mechanism=bad)]), "A", "B", "moderate", [chunk()])
        assert e.status == "verified" and e.mechanism is None
        assert any("mechanism" in n for n in e.notes)


def test_supported_mechanism_is_kept_with_citation():
    mech = {"text": "Bleeding risk is increased when taken together with ibuprofen.",
            "quote": "bleeding risk is increased when taken together with ibuprofen"}
    e = explain_pair(FakeLLM([good(mechanism=mech)]), "A", "B", "major", [chunk()])
    assert e.mechanism == "Bleeding risk is increased when taken together with ibuprofen."
    assert "mechanism" in {c.supports for c in e.citations}


def test_odd_typography_is_cleaned():
    from app.llm.explain import _clean

    assert _clean("high\u2011risk\u202fcombination\u00a0here") == "high-risk combination here"


def test_prompt_demands_close_paraphrase_and_keeps_hedging():
    from app.llm.explain import SYSTEM_PROMPT

    assert "Stay close to the quotes" in SYSTEM_PROMPT
    assert "hedging" in SYSTEM_PROMPT and '"may be appropriate"' in SYSTEM_PROMPT
    assert "Add no causes" in SYSTEM_PROMPT  # the string continuations must not have split words
    assert "Never address the reader" in SYSTEM_PROMPT and "Do not mention the severity" in SYSTEM_PROMPT


# ---- wording guard: the failures seen on real model output ----------------------------------
ACETAMINOPHEN = [
    Chunk("s88-0", "acetaminophen", "ask_doctor_or_pharmacist",
          "Drug: acetaminophen | Section: x | Source: y\n"
          "Ask a doctor or pharmacist before use if you are taking the blood thinning drug warfarin"),
    Chunk("s5158-1", "acetaminophen", "drug_interactions",
          "Drug: acetaminophen | Section: x | Source: y\n"
          "7.2 Anticoagulants Chronic oral acetaminophen use at a dose of 4,000 mg/day has been shown "
          "to cause an increase in international normalized ratio (INR) in some patients who have been "
          "stabilized on sodium warfarin as an anticoagulant. As no studies have been performed "
          "evaluating the short-term use of Acetaminophen Injection in patients on oral anticoagulants, "
          "more frequent assessment of INR may be appropriate in such circumstances."),
]
INR_QUOTE = "more frequent assessment of INR may be appropriate in such circumstances"


def acetaminophen_reply(explanation, **kw):
    return json.dumps({"addresses_pair": True, "explanation": explanation, "mechanism": None,
                       "management_notes": {"text": INR_QUOTE, "quote": INR_QUOTE},
                       "quotes": [{"passage_id": "P2", "quote": "has been shown to cause an increase "
                                   "in international normalized ratio (INR) in some patients"}], **kw})


def test_real_world_embellished_summary_falls_back_to_label_quotes():
    # exactly what the model wrote for acetaminophen + warfarin
    text = ("Acetaminophen can raise the INR in people taking warfarin, making the blood thinner effect "
            "stronger. This interaction is considered moderate. You should have your INR checked more "
            "often while using acetaminophen with warfarin.")
    e = explain_pair(FakeLLM([acetaminophen_reply(text)]), "Acetaminophen (paracetamol)", "Warfarin",
                     "moderate", ACETAMINOPHEN)
    assert e.status == "quotes_only" and e.explanation is None
    assert "stronger" not in json.dumps(e.model_dump()) and "should have" not in json.dumps(e.model_dump())
    assert e.management_notes == INR_QUOTE                       # the label's own hedged wording survives
    assert any("only the label's own sentences" in n for n in e.notes)
    assert {c.supports for c in e.citations} == {"explanation", "management"}


def test_faithful_paraphrase_is_kept():
    text = "Acetaminophen can increase the INR in some patients who take warfarin."
    e = explain_pair(FakeLLM([acetaminophen_reply(text)]), "Acetaminophen (paracetamol)", "Warfarin",
                     "moderate", ACETAMINOPHEN)
    assert e.status == "verified" and e.explanation == text and not any("removed" in n for n in e.notes)


def test_bad_sentences_are_removed_but_good_ones_stay():
    text = ("Acetaminophen can increase the INR in some patients who take warfarin. "
            "You should ask a doctor.")
    e = explain_pair(FakeLLM([acetaminophen_reply(text)]), "Acetaminophen", "Warfarin", "moderate",
                     ACETAMINOPHEN)
    assert e.status == "verified"
    assert e.explanation == "Acetaminophen can increase the INR in some patients who take warfarin."
    assert any("1 sentence(s)" in n for n in e.notes)


@pytest.mark.parametrize("sentence", [
    "You can talk to your doctor about bleeding risk that is increased.",         # addresses the reader
    "Patients taking ibuprofen and warfarin should be monitored closely for bleeding risk.",  # unattributed advice
    "Bleeding risk is increased above 5,000 mg/day with ibuprofen.",              # number not in passages
    "Bleeding risk is increased, meaning ibuprofen makes patients bleed worse.",  # inference
    "Ibuprofen produces dramatic hemorrhagic complications universally.",         # new wording
])
def test_guard_rejects(sentence):
    e = explain_pair(FakeLLM([good()]), "Warfarin", "Ibuprofen", "major", [chunk()])
    assert e.status == "verified"                                  # sanity: the normal sentence passes
    reply = json.loads(good())
    reply["explanation"] = sentence
    e = explain_pair(FakeLLM([json.dumps(reply)]), "Warfarin", "Ibuprofen", "major", [chunk()])
    assert e.status == "quotes_only" and e.explanation is None


def test_advice_is_allowed_when_attributed_to_the_label():
    p = chunk("Closely monitor patients when bleeding risk is increased with ibuprofen in many cases.")
    reply = json.loads(good(quote="Closely monitor patients when bleeding risk is increased with ibuprofen"))
    reply["explanation"] = "The label says patients should be monitored closely."
    assert explain_pair(FakeLLM([json.dumps(reply)]), "Warfarin", "Ibuprofen", "major",
                        [p]).status == "verified"
    reply["explanation"] = "Patients should be monitored closely."
    assert explain_pair(FakeLLM([json.dumps(reply)]), "Warfarin", "Ibuprofen", "major",
                        [p]).status == "quotes_only"


def test_mechanism_text_with_an_inference_is_removed():
    mech = {"text": "Ibuprofen makes bleeding more likely, leading to bruising.",
            "quote": "bleeding risk is increased when taken together with ibuprofen"}
    e = explain_pair(FakeLLM([good(mechanism=mech)]), "Warfarin", "Ibuprofen", "major", [chunk()])
    assert e.status == "verified" and e.mechanism is None
    assert any("went beyond the label wording" in n for n in e.notes)