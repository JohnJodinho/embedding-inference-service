"""HTTP API contract tests for rerank and NER using faked models."""

from app.config import NER_ALIAS, RERANKER_ALIAS

RERANK_BODY = {
    "model": RERANKER_ALIAS,
    "query": "What courses does ZIT offer?",
    "documents": [
        "ZIT offers software engineering courses.",
        "The canteen opens at 8am.",
        "Admissions open in January.",
    ],
}


def test_openapi_documents_rerank_and_ner():
    from app.main import app

    schema = app.openapi()
    for path, method in (("/v1/rerank", "post"), ("/v1/ner", "post")):
        route = schema["paths"][path][method]
        assert route["security"] == [{"BearerAuth": []}]
        for status in ("400", "401", "413", "415", "429", "503", "504"):
            assert status in route["responses"]
        assert route["requestBody"]["required"] is True
    rerank_schema = schema["paths"]["/v1/rerank"]["post"]["requestBody"]["content"][
        "application/json"
    ]["schema"]
    assert rerank_schema["properties"]["documents"]["maxItems"] == 50
    assert "examples" in schema["paths"]["/v1/rerank"]["post"]["requestBody"]["content"][
        "application/json"
    ]
    assert "RerankItem" in schema["components"]["schemas"]
    assert "NerEntity" in schema["components"]["schemas"]


def test_rerank_happy_path(client, nexus_headers):
    response = client.post("/v1/rerank", headers=nexus_headers, json=RERANK_BODY)
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["model"] == RERANKER_ALIAS
    assert [item["index"] for item in body["data"]] == [0, 1, 2]
    assert body["data"][0]["score"] > body["data"][1]["score"]
    assert body["usage"]["candidates"] == 3


def test_rerank_accepts_any_client_key(client, rag_headers, zit_headers):
    for headers in (rag_headers, zit_headers):
        response = client.post("/v1/rerank", headers=headers, json=RERANK_BODY)
        assert response.status_code == 200


def test_rerank_requires_auth(client):
    response = client.post("/v1/rerank", json=RERANK_BODY)
    assert response.status_code == 401


def test_rerank_unknown_model(client, nexus_headers):
    body = dict(RERANK_BODY, model="not-a-reranker")
    response = client.post("/v1/rerank", headers=nexus_headers, json=body)
    assert response.status_code == 400
    assert response.json() == {"error": "unknown_model"}


def test_rerank_empty_query(client, nexus_headers):
    body = dict(RERANK_BODY, query="   ")
    response = client.post("/v1/rerank", headers=nexus_headers, json=body)
    assert response.status_code == 400
    assert response.json() == {"error": "empty_input"}


def test_rerank_empty_documents(client, nexus_headers):
    body = dict(RERANK_BODY, documents=[])
    response = client.post("/v1/rerank", headers=nexus_headers, json=body)
    assert response.status_code == 400
    assert response.json() == {"error": "empty_input"}


def test_rerank_too_many_candidates(client, nexus_headers):
    body = dict(RERANK_BODY, documents=["candidate"] * 51)
    response = client.post("/v1/rerank", headers=nexus_headers, json=body)
    assert response.status_code == 400
    assert response.json() == {"error": "too_many_texts"}


def test_rerank_rejects_unknown_fields(client, nexus_headers):
    body = dict(RERANK_BODY, unexpected=True)
    response = client.post("/v1/rerank", headers=nexus_headers, json=body)
    assert response.status_code == 400
    assert response.json() == {"error": "invalid_input"}


def test_rerank_requires_json_content_type(client, nexus_headers):
    response = client.post(
        "/v1/rerank",
        headers={
            "Authorization": nexus_headers["Authorization"],
            "Content-Type": "text/plain",
        },
        content=b'{"model":"ms-marco-minilm-reranker-v1","query":"q","documents":["d"]}',
    )
    assert response.status_code == 415
    assert response.json() == {"error": "unsupported_media_type"}


def test_rerank_enforces_token_limit(client, nexus_headers, monkeypatch):
    import app.rerank_ner_api as rerank_ner_api_module

    monkeypatch.setattr(
        rerank_ner_api_module,
        "count_reranker_tokens",
        lambda query, document: 600,
    )
    response = client.post("/v1/rerank", headers=nexus_headers, json=RERANK_BODY)
    assert response.status_code == 400
    assert response.json() == {"error": "too_many_tokens"}


def test_rerank_rate_limit_429(client, nexus_headers):
    from app.security import _TokenBucket, rate_limiter

    rate_limiter._buckets.clear()
    rate_limiter._buckets["nexus"] = _TokenBucket(capacity=0, fill_rate=0.0)
    response = client.post("/v1/rerank", headers=nexus_headers, json=RERANK_BODY)
    assert response.status_code == 429


def test_ner_happy_path(client, nexus_headers):
    text = "John Ibrahim works at Zibeh Institute of Technology in Jos."
    response = client.post("/v1/ner", headers=nexus_headers, json={"text": text})
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["model"] == NER_ALIAS
    assert body["usage"]["entities"] == 2
    person = body["data"][0]
    assert person["label"] == "PERSON"
    assert person["text"] == "John Ibrahim"
    assert text[person["start_char"] : person["end_char"]] == "John Ibrahim"
    org = body["data"][1]
    assert org["label"] == "ORG"
    assert text[org["start_char"] : org["end_char"]] == org["text"]
    assert all(set(item) == {"text", "label", "start_char", "end_char"} for item in body["data"])


def test_ner_no_entities_returns_empty_list(client, nexus_headers):
    response = client.post(
        "/v1/ner", headers=nexus_headers, json={"text": "The sky is blue today."}
    )
    assert response.status_code == 200
    assert response.json()["data"] == []
    assert response.json()["usage"] == {"entities": 0}


def test_ner_requires_auth(client):
    response = client.post("/v1/ner", json={"text": "John Ibrahim"})
    assert response.status_code == 401


def test_ner_empty_text(client, nexus_headers):
    response = client.post("/v1/ner", headers=nexus_headers, json={"text": "   "})
    assert response.status_code == 400
    assert response.json() == {"error": "empty_input"}


def test_ner_text_too_long(client, nexus_headers, monkeypatch):
    from dataclasses import replace

    import app.rerank_ner_api as rerank_ner_api_module

    monkeypatch.setattr(
        rerank_ner_api_module,
        "settings",
        replace(rerank_ner_api_module.settings, max_ner_chars_per_text=5),
    )
    response = client.post(
        "/v1/ner", headers=nexus_headers, json={"text": "this is too long"}
    )
    assert response.status_code == 400
    assert response.json() == {"error": "text_too_long"}


def test_ner_rejects_unknown_fields(client, nexus_headers):
    response = client.post(
        "/v1/ner", headers=nexus_headers, json={"text": "John Ibrahim", "extra": 1}
    )
    assert response.status_code == 400
    assert response.json() == {"error": "invalid_input"}
