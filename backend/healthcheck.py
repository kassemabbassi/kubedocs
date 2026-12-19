"""Checks that the whole environment works. Run: python healthcheck.py"""
import sys
import time

import ollama
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from app.config import EMBEDDING_MODEL, LLM_MODEL, LLM_NUM_CTX

failures = 0


def run(name, check):
    """Run one check and print OK or FAIL."""
    global failures
    start = time.perf_counter()
    try:
        detail = check()
        print(f"[ OK ]  {name}  ({time.perf_counter() - start:.1f}s)  {detail}")
    except Exception as error:
        failures += 1
        print(f"[FAIL]  {name}: {error}")


def embed(text):
    return ollama.embed(model=EMBEDDING_MODEL, input=text).embeddings[0]


def check_llm():
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": "Reply with the single word: OK"}],
        options={"num_ctx": LLM_NUM_CTX, "temperature": 0},
    )
    return repr(response.message.content.strip()[:40])


def check_embeddings():
    vector = embed("search_query: how to roll back a deployment")
    return f"vector size = {len(vector)}"


def check_vector_search():
    docs = [
        "Use kubectl rollout undo to revert a Deployment to a previous revision.",
        "A Service exposes a set of Pods on a stable IP address.",
    ]
    client = QdrantClient(":memory:")  # temporary database, nothing saved
    vectors = [embed("search_document: " + d) for d in docs]
    client.create_collection(
        "test",
        vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
    )
    client.upsert(
        "test",
        points=[
            models.PointStruct(id=i, vector=v, payload={"text": d})
            for i, (d, v) in enumerate(zip(docs, vectors))
        ],
    )
    query = embed("search_query: how can I go back to the previous version of my app?")
    best = client.query_points("test", query=query, limit=1).points[0]
    assert "rollout undo" in best.payload["text"], "wrong chunk was retrieved"
    return f"top result score = {best.score:.2f}"


def check_bm25():
    docs = [
        "use kubectl rollout undo to revert a deployment",
        "a service exposes pods on a stable ip address",
        "a configmap stores configuration data as key value pairs",
        "a namespace isolates resources inside a cluster",
    ]
    bm25 = BM25Okapi([d.split() for d in docs])
    scores = bm25.get_scores("rollout undo".split())
    assert scores[0] == max(scores), "BM25 should rank document 0 first"
    return f"scores = {[round(float(s), 2) for s in scores]}"


if __name__ == "__main__":
    print("--- kubedocs environment check ---")
    run("LLM generation (llama3.1:8b)", check_llm)
    run("Embeddings (nomic-embed-text)", check_embeddings)
    run("Vector search (Qdrant)", check_vector_search)
    run("Keyword search (BM25)", check_bm25)
    print("----------------------------------")
    print("All good!" if failures == 0 else f"{failures} check(s) failed.")
    sys.exit(1 if failures else 0)