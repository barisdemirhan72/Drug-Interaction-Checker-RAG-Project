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
    return json.dumps({"addresses_pair": True, "explanation": "The label says bleeding risk goes up.",
                       "mechanism": None, "management_notes": "Monitor closely.",
                       "quotes": [{"passage_id": "P1", "quote": quote}], **kw})


def quote_from_prompt(user: str) -> str:
    body = re.search(r"\[P1\][^\n]*\n(.+?)(?:\n\n|$)", user, re.DOTALL).group(1)
    return " ".join(body.split()[:8])


def smart_reply(user: str) -> str:
    return json.dumps({"addresses_pair": True, "explanation": "The label describes added bleeding risk.",
                       "mechanism": None, "management_notes": None,
                       "quotes": [{"passage_id": "P1", "quote": quote_from_prompt(user)}]})


# ---- grounding / verification -------------------------------------------------------
def test_verified_explanation_with_citation():
    e = explain_pair(FakeLLM([good()]), "Warfarin", "Ibuprofen", "major", [chunk()])
    assert e.status == "verified" and e.explanation
    assert e.citations[0].passage_id == "P1" and e.citations[0].drug == "ibuprofen"
    assert e.management_notes == "Monitor closely."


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
    text = "Patients on “coumarin-type” anticoagulants should be monitored – bleeding has been reported."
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
def test_llm_endpoint_defaults():
    s = Settings(llm_provider="groq", groq_api_key="gsk")
    assert s.llm_endpoint == ("https://api.groq.com/openai/v1", "gsk", "llama-3.3-70b-versatile")
    assert s.llm_configured and not Settings(llm_provider="groq").llm_configured
    assert not Settings(llm_provider="openai", llm_api_key="k").llm_configured   # model required
    assert Settings(llm_provider="openai", llm_api_key="k", llm_model="m").llm_configured
    assert Settings(llm_provider="ollama", llm_model="llama3").llm_configured    # no key needed
    assert Settings(llm_provider="custom", llm_base_url="http://x/v1", llm_api_key="k",
                    llm_model="m").llm_configured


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
