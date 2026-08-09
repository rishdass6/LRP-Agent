

import json

from qdrant_client import models
from RAG import collection_name, dense_model, qdrant_c, sparse_model


def get_chunks(chunk_ids: list) -> list[dict]:
    points = qdrant_c.retrieve(
        collection_name=collection_name,
        ids = chunk_ids,
        with_payload=True,
        with_vectors=False
    )
    return [
        {"text": p.payload["text"], "metadata": {k: v for k, v in p.payload.items() if k != "text"}} for p in points
    ]


def query_search(query_text: str, top_k: int = 5):
    query_dense = list(dense_model.embed([query_text]))[0]
    query_sparse_raw = list(sparse_model.embed([query_text]))[0]

    query_sparse = models.SparseVector(
        indices=query_sparse_raw.indices.tolist(),
        values=query_sparse_raw.values.tolist()
    )

    response = qdrant_c.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(
                query=query_dense,
                using="dense",
                limit=top_k * 2,
            ),
            models.Prefetch(
                query=query_sparse,
                using="sparse",
                limit=top_k * 2,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k
    )

    top_chunks = []
    for hit in response.points:
        top_chunks.append({
            "chunk_id": hit.id,
            "score": hit.score,
            "text": hit.payload.get("text"),
            "metadata": hit.payload
        })

    return top_chunks

def search_and_read(query: str, max_results: int = 3) -> str:

    import requests
    from bs4 import BeautifulSoup
    from ddgs import DDGS
    final_results = []

    try:
        with DDGS() as ddgs:
            search_result = list(ddgs.text(query, max_results=max_results))

        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}

        for result in search_result:
            url = result.get('href')
            if not url:
                continue

            try:
                response = requests.get(url, headers=headers, timeout=10)
                response.raise_for_status()

                soup = BeautifulSoup(response.text, 'html.parser')
                paragraphs = soup.find_all('p')

                full_text = " ".join([p.get_text().strip() for p in paragraphs if p.get_text().strip()])
                words = full_text.split()

                truncated_text = " ".join(words[:300])
                if len(words) > 300:
                    truncated_text += "..."

                final_results.append({
                    "title": result.get('title'),
                    "url": url,
                    "content": truncated_text
                })

            except requests.RequestException as e:
                final_results.append({
                    "title": result.get('title'),
                    "url": url,
                    "error": f"Failed to fetch content: {e!s}"
                })

        return json.dumps(final_results, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Search workflow failed: {e!s}"})