from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.engine import Case, ComplaintEngine, IssueScore, build_default_engine
from app.main import create_app


class FakeEngine:
    router_name = "fake"
    can_rerank = True

    def route(self, text: str, k: int) -> list[IssueScore]:
        return [IssueScore(f"issue {i}", 1.0 / (i + 2)) for i in range(k)]

    def similar(self, text: str, k: int, rerank: bool) -> list[Case]:
        return [Case(str(i), "2024-01-01", "Fraud or scam", "Mobile or digital wallet", "Co", text[:10], 1.0 - i / 10) for i in range(k)]


class NoRerankerEngine(FakeEngine):
    can_rerank = False


def client(engine: type[FakeEngine] = FakeEngine) -> TestClient:
    return TestClient(create_app(engine))


TEXT = "I sent money with a payment app and never received the item I paid for."


def test_health():
    with client() as c:
        assert c.get("/health").json() == {"status": "ok"}


def test_route_returns_k_issues():
    with client() as c:
        r = c.post("/route", json={"text": TEXT, "k": 2})
        assert r.status_code == 200
        body = r.json()
        assert body["router"] == "fake"
        assert [i["issue"] for i in body["issues"]] == ["issue 0", "issue 1"]


def test_similar_returns_cases():
    with client() as c:
        r = c.post("/similar", json={"text": TEXT, "k": 3, "rerank": True})
        assert r.status_code == 200
        body = r.json()
        assert body["reranked"] is True and len(body["cases"]) == 3


def test_reranked_reports_what_ran_not_what_was_asked():
    with client() as c:
        assert c.post("/similar", json={"text": TEXT, "rerank": False}).json()["reranked"] is False
    with client(NoRerankerEngine) as c:  # service started with COMPLAINTIQ_RERANKER=0: scores stay cosine
        r = c.post("/similar", json={"text": TEXT, "rerank": True})
        assert r.status_code == 200 and r.json()["reranked"] is False


def test_requests_are_validated():
    with client() as c:
        assert c.post("/route", json={"text": "too short"}).status_code == 422
        assert c.post("/similar", json={"text": TEXT, "k": 500}).status_code == 422


@pytest.mark.parametrize("url", ["/route", "/similar"])
@pytest.mark.parametrize("text", ["XXXX XXXX XX/XX/XXXX XXXX XXXX", " " * 30, "?!" * 15])
def test_narrative_without_words_is_rejected(url: str, text: str):
    with client() as c:
        r = c.post(url, json={"text": text})
        assert r.status_code == 422 and "no words" in r.json()["detail"][0]["msg"]
        assert c.post(url, json={"text": "XXXX XXXX froze my account on XX/XX/XXXX"}).status_code == 200


def test_unknown_router_is_rejected_before_loading_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ValueError, match="unknown router 'distilbret'"):
        ComplaintEngine(tmp_path, router="distilbret")  # used to serve TF-IDF and report "distilbret"
    monkeypatch.setenv("COMPLAINTIQ_ROUTER", "bert")
    with pytest.raises(ValueError, match="expected one of tfidf, distilbert"):
        build_default_engine()
