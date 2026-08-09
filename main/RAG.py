
import hashlib
import json
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

qdrant_c = QdrantClient(path="./qdrant_storage")
collection_name = "document_data"

dense_model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

from dataunit import ExtractionUnit

# qdrant_c = QdrantClient(path="./qdrant_storage")
# collection_name = "document_data"
if not qdrant_c.collection_exists(collection_name):
    qdrant_c.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(size=384, distance=Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=SparseIndexParams(),
                modifier=Modifier.IDF
            )
        }
    )

def _chunks_hash(chunks: list[ExtractionUnit]) -> str:
    payload = json.dumps(
        [{"chunk_id": c.metadata["chunk_id"], "text": c.text} for c in chunks],
        sort_keys=True
    )
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def rag_make(units: list[ExtractionUnit], file_path: str, batch_size: int = 100):
    original_path = Path(file_path)
    new_path = original_path.relative_to("documents")
    folder = Path("chunk_data") / new_path
    hash_file = folder / (new_path.stem + ".hash")

    current_hash = _chunks_hash(units)

    status = _make_vector_database(units, batch_size)
    if status:
        print("Successfully made Vector Database")

    if hash_file.exists() and hash_file.read_text().strip() == current_hash:
        print(f"No changes detected for {file_path} - skipping ingestion.")
        return

    status = _dump_chunks(units, file_path)
    if status:
        print("Successfully created JSON chunks")


    folder.mkdir(parents=True, exist_ok=True)
    hash_file.write_text(current_hash)


def _dump_chunks(chunks: list[ExtractionUnit], file_path: str):
    original_path = Path(file_path)
    new_path = original_path.relative_to("documents")
    new_folder = Path("chunk_data") / new_path
    new_folder.mkdir(parents=True, exist_ok=True)

    out_file = new_folder / (new_path.stem + ".json")

    json_chunks = []
    for chunk in chunks:
        json_chunk = {
            "chunk_id": chunk.metadata["chunk_id"],
            "text": chunk.text,
            "metadata": {
                "source_file": chunk.metadata["source_file"],
                "file_type": chunk.metadata["file_type"],
                "first_sentence": chunk.metadata["first_sentence"],
                "last_sentence": chunk.metadata["last_sentence"]
            }
        }
        if chunk.metadata.get("pages"):
            json_chunk["metadata"]["pages"] = chunk.metadata["pages"]
        if chunk.metadata.get("slides"):
            json_chunk["metadata"]["slides"] = chunk.metadata["slides"]

        json_chunks.append(json_chunk)

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(json_chunks, f, indent = 2, ensure_ascii=False)

    return True


def _make_vector_database(chunks: list[ExtractionUnit], batch_size: int = 100):

    texts = [chunk.text for chunk in chunks]

    dense_embeddings = list(dense_model.embed(texts))
    sparse_embeddings = list(sparse_model.embed(texts))

    points = []
    for chunk, dense_emb, sparse_emb in zip(chunks, dense_embeddings, sparse_embeddings):
        point_id = chunk.metadata["chunk_id"]

        qdrant_sparse = SparseVector(
            indices=sparse_emb.indices.tolist(),
            values=sparse_emb.values.tolist()
        )

        point = PointStruct(
            id=point_id,
            vector={
                "dense": dense_emb,
                "sparse": qdrant_sparse
            },
            payload={
                "text": chunk.text,
                "source_file": chunk.metadata["source_file"],
                "file_type": chunk.metadata["file_type"]
            }
        )
        if chunk.metadata.get("pages"):
            point.payload["pages"] = chunk.metadata["pages"]
        if chunk.metadata.get("slides"):
            point.payload["slides"] = chunk.metadata["slides"]

        points.append(point)

    for i in range(0, len(points), batch_size):
        batch = points[i: i + batch_size]
        qdrant_c.upsert(
            collection_name=collection_name,
            points = batch
        )

    return True