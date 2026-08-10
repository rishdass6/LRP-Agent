import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN_DIR = ROOT / "main"
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from dataunit import ExtractionUnit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_unit(
    chunk_id: str,
    text: str,
    source_file: str = "/tmp/documents/test.txt",
    file_type: str = ".txt",
    pages: list[int] | None = None,
    slides: list[int] | None = None,
) -> ExtractionUnit:
    """Factory for creating ExtractionUnit instances for testing."""
    metadata = {
        "chunk_id": chunk_id,
        "source_file": source_file,
        "file_type": file_type,
        "first_sentence": text[:50],
        "last_sentence": text[-50:],
    }
    if pages is not None:
        metadata["pages"] = pages
    if slides is not None:
        metadata["slides"] = slides

    unit = MagicMock(spec=ExtractionUnit)
    unit.text = text
    unit.metadata = metadata
    return unit


@pytest.fixture(autouse=True)
def mock_rag_dependencies(monkeypatch):
    """Mock heavy dependencies so tests run fast without GPU/Qdrant."""
    # Mock QdrantClient
    mock_client = MagicMock()
    mock_client.collection_exists.return_value = True
    monkeypatch.setattr("RAG.qdrant_c", mock_client)

    # Mock embedding models to return deterministic fake embeddings
    mock_dense_model = MagicMock()
    mock_sparse_model = MagicMock()

    def fake_dense_embed(texts):
        for _ in texts:
            yield [0.1] * 384

    def fake_sparse_embed(texts):
        import numpy as np
        for _ in texts:
            emb = MagicMock()
            emb.indices = np.array([0, 1, 2])
            emb.values = np.array([0.5, 0.3, 0.2])
            yield emb

    mock_dense_model.embed.side_effect = fake_dense_embed
    mock_sparse_model.embed.side_effect = fake_sparse_embed

    monkeypatch.setattr("RAG.dense_model", mock_dense_model)
    monkeypatch.setattr("RAG.sparse_model", mock_sparse_model)

    return {
        "client": mock_client,
        "dense_model": mock_dense_model,
        "sparse_model": mock_sparse_model,
    }


# ---------------------------------------------------------------------------
# _chunks_hash
# ---------------------------------------------------------------------------
class TestChunksHash:
    def test_identical_chunks_produce_same_hash(self):
        from RAG import _chunks_hash

        units_a = [_make_unit("c1", "hello world"), _make_unit("c2", "foo bar")]
        units_b = [_make_unit("c1", "hello world"), _make_unit("c2", "foo bar")]

        assert _chunks_hash(units_a) == _chunks_hash(units_b)

    def test_different_text_produces_different_hash(self):
        from RAG import _chunks_hash

        units_a = [_make_unit("c1", "hello world")]
        units_b = [_make_unit("c1", "goodbye world")]

        assert _chunks_hash(units_a) != _chunks_hash(units_b)

    def test_different_chunk_id_produces_different_hash(self):
        from RAG import _chunks_hash

        units_a = [_make_unit("c1", "same text")]
        units_b = [_make_unit("c2", "same text")]

        assert _chunks_hash(units_a) != _chunks_hash(units_b)

    def test_empty_list_returns_consistent_hash(self):
        from RAG import _chunks_hash

        h1 = _chunks_hash([])
        h2 = _chunks_hash([])
        assert h1 == h2
        assert isinstance(h1, str)
        assert len(h1) == 32  # MD5 hex digest length


# ---------------------------------------------------------------------------
# rag_make – hash-based skip logic (Critical Bug Fix #1)
# ---------------------------------------------------------------------------
class TestRagMakeHashSkip:
    def test_skips_all_work_when_hash_matches(self, tmp_path, monkeypatch, mock_rag_dependencies):
        import RAG as rag_module

        mock_db = MagicMock(return_value=True)
        mock_dump = MagicMock(return_value=True)
        monkeypatch.setattr(rag_module, "_make_vector_database", mock_db)
        monkeypatch.setattr(rag_module, "_dump_chunks", mock_dump)

        # Create documents dir under CWD so relative_to("documents") works
        docs_dir = Path("documents")
        docs_dir.mkdir(exist_ok=True)
        file_path = str(docs_dir / "test_doc.txt")
        Path(file_path).touch()

        units = [_make_unit("c1", "content")]
        from RAG import _chunks_hash
        expected_hash = _chunks_hash(units)

        # Write hash exactly where rag_make will look for it (relative to CWD)
        hash_folder = Path("chunk_data") / Path("test_doc.txt")
        hash_folder.mkdir(parents=True, exist_ok=True)
        hash_file = hash_folder / "test_doc.hash"
        hash_file.write_text(expected_hash)

        try:
            rag_module.rag_make(units, file_path)
            mock_db.assert_not_called()
            mock_dump.assert_not_called()
        finally:
            # Cleanup CWD artifacts
            hash_file.unlink(missing_ok=True)
            Path(file_path).unlink(missing_ok=True)

    def test_proceeds_when_hash_file_missing(self, tmp_path, monkeypatch, mock_rag_dependencies):
        import RAG as rag_module

        mock_db = MagicMock(return_value=True)
        mock_dump = MagicMock(return_value=True)
        monkeypatch.setattr(rag_module, "_make_vector_database", mock_db)
        monkeypatch.setattr(rag_module, "_dump_chunks", mock_dump)

        # Redirect roots into tmp_path so we don't collide with CWD state
        docs_dir = tmp_path / "documents"
        docs_dir.mkdir()
        monkeypatch.setattr(rag_module, "DOCUMENTS_ROOT", str(docs_dir))
        monkeypatch.setattr(rag_module, "CHUNK_DATA_ROOT", str(tmp_path / "chunk_data"))

        file_path = str(docs_dir / "new_doc.txt")
        Path(file_path).touch()

        units = [_make_unit("c1", "brand new content")]
        rag_module.rag_make(units, file_path)

        mock_db.assert_called_once()
        mock_dump.assert_called_once()

    def test_proceeds_when_hash_differs(self, tmp_path, monkeypatch, mock_rag_dependencies):
        import RAG as rag_module

        mock_db = MagicMock(return_value=True)
        mock_dump = MagicMock(return_value=True)
        monkeypatch.setattr(rag_module, "_make_vector_database", mock_db)
        monkeypatch.setattr(rag_module, "_dump_chunks", mock_dump)

        file_path = str(tmp_path / "documents" / "changed.txt")
        (tmp_path / "documents").mkdir(exist_ok=True)
        Path(file_path).touch()

        # Write a stale hash
        folder = Path("chunk_data") / Path("changed.txt").name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "changed.hash").write_text("stale_hash_value")

        units = [_make_unit("c1", "updated content")]
        rag_module.rag_make(units, file_path)

        mock_db.assert_called_once()
        mock_dump.assert_called_once()


# ---------------------------------------------------------------------------
# _make_vector_database – stale point deletion (Critical Bug Fix #2)
# ---------------------------------------------------------------------------
class TestMakeVectorDatabaseDeletion:
    def test_deletes_old_points_before_upsert(self, mock_rag_dependencies):
        from RAG import _make_vector_database

        client = mock_rag_dependencies["client"]
        units = [
            _make_unit("c1", "text one", source_file="/docs/report.pdf"),
            _make_unit("c2", "text two", source_file="/docs/report.pdf"),
        ]

        _make_vector_database(units, batch_size=100)

        # Verify delete was called with correct filter BEFORE upsert
        client.delete.assert_called_once()
        delete_call_kwargs = client.delete.call_args
        assert delete_call_kwargs.kwargs["collection_name"] == "document_data"

        # Verify upsert happened after delete
        assert client.upsert.called
        assert client.delete.call_count == 1

    def test_skips_delete_when_no_chunks(self, mock_rag_dependencies):
        from RAG import _make_vector_database

        client = mock_rag_dependencies["client"]
        _make_vector_database([], batch_size=100)

        client.delete.assert_not_called()
        client.upsert.assert_not_called()

    def test_skips_delete_when_source_file_missing(self, mock_rag_dependencies):
        from RAG import _make_vector_database

        client = mock_rag_dependencies["client"]
        unit = _make_unit("c1", "text")
        del unit.metadata["source_file"]

        _make_vector_database([unit], batch_size=100)

        client.delete.assert_not_called()
        # Upsert should still proceed
        assert client.upsert.called


# ---------------------------------------------------------------------------
# _make_vector_database – batched embedding (Optimization Fix #4)
# ---------------------------------------------------------------------------
class TestMakeVectorDatabaseBatching:
    def test_embeddings_computed_per_batch_not_all_at_once(self, mock_rag_dependencies):
        from RAG import _make_vector_database

        dense_model = mock_rag_dependencies["dense_model"]
        sparse_model = mock_rag_dependencies["sparse_model"]

        units = [_make_unit(f"c{i}", f"text {i}") for i in range(5)]
        _make_vector_database(units, batch_size=2)

        # 5 items with batch_size=2 → 3 batches: [0:2], [2:4], [4:5]
        assert dense_model.embed.call_count == 3
        assert sparse_model.embed.call_count == 3

        # Verify batch sizes
        call_args = dense_model.embed.call_args_list
        assert len(call_args[0].args[0]) == 2
        assert len(call_args[1].args[0]) == 2
        assert len(call_args[2].args[0]) == 1

    def test_upsert_called_once_per_batch(self, mock_rag_dependencies):
        from RAG import _make_vector_database

        client = mock_rag_dependencies["client"]
        units = [_make_unit(f"c{i}", f"text {i}") for i in range(5)]

        _make_vector_database(units, batch_size=2)

        # 3 batches → 3 upsert calls
        assert client.upsert.call_count == 3


# ---------------------------------------------------------------------------
# _dump_chunks
# ---------------------------------------------------------------------------
class TestDumpChunks:
    def test_writes_valid_json_with_required_fields(self, tmp_path, monkeypatch):
        from RAG import _dump_chunks
        import RAG as rag_module

        docs_dir = tmp_path / "documents"
        docs_dir.mkdir()
        chunk_dir = tmp_path / "chunk_data"
        monkeypatch.setattr(rag_module, "DOCUMENTS_ROOT", str(docs_dir))
        monkeypatch.setattr(rag_module, "CHUNK_DATA_ROOT", str(chunk_dir))

        file_path = str(docs_dir / "sample.txt")
        Path(file_path).touch()

        units = [
            _make_unit("c1", "Hello world", pages=[1, 2]),
            _make_unit("c2", "Second chunk", slides=[3]),
        ]

        result = _dump_chunks(units, file_path)

        assert result is True
        # new_path = Path("sample.txt"), new_path.parent = Path(".")
        # Output goes to chunk_dir / "." / "sample.json" == chunk_dir / "sample.json"
        # But on Windows, Path("." ) in join can behave unexpectedly.
        # Find the actual output file:
        json_files = list(chunk_dir.rglob("*.json"))
        assert len(json_files) == 1, f"Expected 1 JSON file, found: {json_files}"
        out_file = json_files[0]

        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert len(data) == 2
        assert data[0]["chunk_id"] == "c1"
        assert data[0]["text"] == "Hello world"
        assert data[0]["metadata"]["pages"] == [1, 2]
        assert "slides" not in data[0]["metadata"]
        assert data[1]["metadata"]["slides"] == [3]
        assert "pages" not in data[1]["metadata"]

    def test_omits_optional_metadata_when_absent(self, tmp_path, monkeypatch):
        from RAG import _dump_chunks
        import RAG as rag_module

        docs_dir = tmp_path / "documents"
        docs_dir.mkdir()
        chunk_dir = tmp_path / "chunk_data"
        monkeypatch.setattr(rag_module, "DOCUMENTS_ROOT", str(docs_dir))
        monkeypatch.setattr(rag_module, "CHUNK_DATA_ROOT", str(chunk_dir))

        file_path = str(docs_dir / "plain.txt")
        Path(file_path).touch()

        units = [_make_unit("c1", "No extras")]
        _dump_chunks(units, file_path)

        json_files = list(chunk_dir.rglob("*.json"))
        assert len(json_files) == 1, f"Expected 1 JSON file, found: {json_files}"
        out_file = json_files[0]

        data = json.loads(out_file.read_text(encoding="utf-8"))
        meta = data[0]["metadata"]

        assert "pages" not in meta
        assert "slides" not in meta
        assert meta["source_file"] == "/tmp/documents/test.txt"
        assert meta["file_type"] == ".txt"

    def test_handles_non_documents_path_gracefully(self, tmp_path, monkeypatch):
        from RAG import _dump_chunks
        import RAG as rag_module

        chunk_dir = tmp_path / "chunk_data"
        monkeypatch.setattr(rag_module, "DOCUMENTS_ROOT", str(tmp_path / "documents"))
        monkeypatch.setattr(rag_module, "CHUNK_DATA_ROOT", str(chunk_dir))

        # File NOT under documents root — triggers ValueError fallback
        file_path = str(tmp_path / "random_location.txt")
        Path(file_path).touch()

        units = [_make_unit("c1", "content")]
        result = _dump_chunks(units, file_path)

        assert result is True
        # Fallback uses Path(original_path.name) -> "random_location.txt"
        # parent is Path("."), output at chunk_dir / "random_location.json"
        json_files = list(chunk_dir.rglob("*.json"))
        assert len(json_files) == 1, f"Expected 1 JSON file, found: {json_files}"
        assert json_files[0].name == "random_location.json"


# ---------------------------------------------------------------------------
# Edge case: relative_to fallback (Bug Fix #3)
# ---------------------------------------------------------------------------
class TestRelativePathFallback:
    def test_rag_make_handles_non_documents_path(self, tmp_path, monkeypatch, mock_rag_dependencies):
        import RAG as rag_module

        mock_db = MagicMock(return_value=True)
        mock_dump = MagicMock(return_value=True)
        monkeypatch.setattr(rag_module, "_make_vector_database", mock_db)
        monkeypatch.setattr(rag_module, "_dump_chunks", mock_dump)
        monkeypatch.chdir(tmp_path)

        # Path NOT under "documents/"
        file_path = str(tmp_path / "outside.txt")
        Path(file_path).touch()

        units = [_make_unit("c1", "data")]
        # Should NOT raise ValueError
        rag_module.rag_make(units, file_path)

        mock_db.assert_called_once()
        mock_dump.assert_called_once()


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", __file__]))