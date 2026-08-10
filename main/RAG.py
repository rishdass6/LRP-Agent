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
from qdrant_client.models import FieldCondition, Filter, MatchValue


from dataunit import ExtractionUnit

# ====== GLOBAL VARS & INITIALIZATION ======

# Initialize local Qdrant client and set the target collection name
qdrant_c = QdrantClient(path="./qdrant_storage")
collection_name = "document_data"

# Load the dense (semantic) and sparse (keyword/BM25) embedding models
dense_model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

# Root directories for source documents and output chunk data
DOCUMENTS_ROOT = "documents"
CHUNK_DATA_ROOT = "chunk_data"

# Create the Qdrant collection if it doesn't already exist,
# configuring it for both dense (cosine) and sparse (IDF) vectors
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

# ====== HELPERS ======

def _chunks_hash(chunks: list[ExtractionUnit]) -> str:
    """
    Generate a deterministic MD5 hash of the provided chunks for change detection.
    
    Serializes the chunk IDs and text content into a JSON string with sorted keys
    to ensure that identical chunk sets always produce the same hash, regardless
    of dictionary insertion order.

    Args:
        chunks (list[ExtractionUnit]): The list of extraction units to hash.

    Returns:
        str: The hexadecimal MD5 digest of the serialized chunks.
    """
    # Build a lightweight payload containing only the identifying text and IDs
    payload = json.dumps(
        [{"chunk_id": c.metadata["chunk_id"], "text": c.text} for c in chunks],
        sort_keys=True
    )
    
    # Encode to UTF-8 and return the hex digest
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def rag_make(units: list[ExtractionUnit], file_path: str, batch_size: int = 100):
    """
    Main ingestion entry point that processes documents only if their content has changed.
    
    Resolves the file path, computes a hash of the current chunks, and compares it
    against a stored hash file. If the content is unchanged, ingestion is skipped to
    save compute. Otherwise, it updates the vector database, dumps the chunks to JSON,
    and writes the new hash file.

    Args:
        units (list[ExtractionUnit]): The list of extracted document chunks.
        file_path (str): The original file path of the source document.
        batch_size (int, optional): The number of chunks to process per embedding batch. 
            Defaults to 100.
    """
    # Resolve the relative path from the documents root, falling back to the 
    # filename if the file is located outside the standard documents directory
    original_path = Path(file_path)
    try:
        new_path = original_path.relative_to(DOCUMENTS_ROOT)
    except ValueError:
        new_path = Path(original_path.name)
        
    # Determine the output folder and the specific hash file for this document
    folder = Path(CHUNK_DATA_ROOT) / new_path
    hash_file = folder / (new_path.stem + ".hash")

    # Compute the current hash of the incoming chunks
    current_hash = _chunks_hash(units)

    # Check if the hash file exists and matches the current hash; skip if unchanged
    if hash_file.exists() and hash_file.read_text().strip() == current_hash:
        print(f"No changes detected for {file_path} - skipping ingestion.")
        return

    # Ingest into the vector database (handles deletion of stale points)
    status = _make_vector_database(units, batch_size)
    if status:
        print("Successfully made Vector Database")

    # Dump the raw chunks and metadata to a JSON file
    status = _dump_chunks(units, file_path)
    if status:
        print("Successfully created JSON chunks")

    # Ensure the output directory exists and write the new hash file 
    # to prevent redundant processing on the next run
    folder.mkdir(parents=True, exist_ok=True)
    hash_file.write_text(current_hash)


def _dump_chunks(chunks: list[ExtractionUnit], file_path: str):
    """
    Serialize extracted chunks and their metadata into a JSON file.
    
    Creates a structured JSON representation of the chunks, preserving required
    metadata (like source file and boundaries) as well as optional metadata 
    (like page or slide numbers) if present.

    Args:
        chunks (list[ExtractionUnit]): The list of extracted document chunks.
        file_path (str): The original file path of the source document.

    Returns:
        bool: True if the JSON file was successfully written.
    """
    # Resolve the relative path, falling back to the filename if outside DOCUMENTS_ROOT
    original_path = Path(file_path)
    try:
        new_path = original_path.relative_to(DOCUMENTS_ROOT)
    except ValueError:
        new_path = Path(original_path.name)
        
    # Create the target directory structure under CHUNK_DATA_ROOT
    new_folder = Path(CHUNK_DATA_ROOT) / new_path
    new_folder.mkdir(parents=True, exist_ok=True)

    # Define the output JSON filename based on the source document's stem
    out_file = new_folder / (new_path.stem + ".json")

    # Build the JSON-serializable list of chunks
    json_chunks = []
    for chunk in chunks:
        # Construct the base chunk dictionary with required fields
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
        # Conditionally append optional metadata fields if they exist
        if chunk.metadata.get("pages"):
            json_chunk["metadata"]["pages"] = chunk.metadata["pages"]
        if chunk.metadata.get("slides"):
            json_chunk["metadata"]["slides"] = chunk.metadata["slides"]

        json_chunks.append(json_chunk)

    # Write the constructed list to disk as formatted, UTF-8 encoded JSON
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(json_chunks, f, indent = 2, ensure_ascii=False)

    return True


def _make_vector_database(chunks: list[ExtractionUnit], batch_size: int = 100):
    """
    Embed chunks and upsert them into the Qdrant vector database in batches.
    
    Before inserting new vectors, deletes any existing points associated with 
    the source file to prevent stale data from accumulating when a document is 
    updated. Embeddings are computed in batches to manage memory usage efficiently.

    Args:
        chunks (list[ExtractionUnit]): The list of extracted document chunks to embed.
        batch_size (int, optional): The number of texts to embed and upsert per batch. 
            Defaults to 100.

    Returns:
        bool: True if the database operations completed successfully.
    """
    # Delete stale points for this specific source file before inserting new ones
    if chunks:
        source_file = chunks[0].metadata.get("source_file")
        if source_file:
            qdrant_c.delete(
                collection_name=collection_name,
                points_selector=Filter(
                    must=[FieldCondition(key="source_file", match=MatchValue(value=source_file))]
                ),
            )
   
    # Extract the raw text from all chunks for embedding
    texts = [chunk.text for chunk in chunks]

    # Process embeddings and upserts in batches to avoid memory spikes
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i: i + batch_size]
        batch_chunks = chunks[i: i + batch_size]

        # Generate dense (semantic) and sparse (keyword/BM25) embeddings for the batch
        dense_embeddings = list(dense_model.embed(batch_texts))
        sparse_embeddings = list(sparse_model.embed(batch_texts))

        points = []
        # Construct Qdrant PointStructs for each chunk in the batch
        for chunk, dense_emb, sparse_emb in zip(batch_chunks, dense_embeddings, sparse_embeddings):
            point_id = chunk.metadata["chunk_id"]

            # Format the sparse vector indices and values for Qdrant
            qdrant_sparse = SparseVector(
                indices=sparse_emb.indices.tolist(),
                values=sparse_emb.values.tolist()
            )

            # Build the point with both dense and sparse vectors, plus searchable payload
            point = PointStruct(
                id=point_id,
                vector={
                    "dense": dense_emb,
                    "sparse": qdrant_sparse
                },
                payload={
                    "text": chunk.text,
                    "source_file": chunk.metadata.get("source_file"),
                    "file_type": chunk.metadata.get("file_type")
                }
            )
            # Conditionally add optional metadata to the payload
            if chunk.metadata.get("pages"):
                point.payload["pages"] = chunk.metadata["pages"]
            if chunk.metadata.get("slides"):
                point.payload["slides"] = chunk.metadata["slides"]

            points.append(point)
        
        # Upsert the constructed batch of points into the Qdrant collection
        qdrant_c.upsert(
            collection_name=collection_name,
            points = points
        )

    return True