import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[1]
MAIN_DIR = ROOT / "main"
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def mock_tools_dependencies(monkeypatch):
    """Mock qdrant client and embedding models so tests run without external services."""
    mock_client = MagicMock()
    mock_dense_model = MagicMock()
    mock_sparse_model = MagicMock()

    monkeypatch.setattr("tools.qdrant_c", mock_client)
    monkeypatch.setattr("tools.dense_model", mock_dense_model)
    monkeypatch.setattr("tools.sparse_model", mock_sparse_model)

    return {
        "client": mock_client,
        "dense_model": mock_dense_model,
        "sparse_model": mock_sparse_model
    }

def _make_fake_point(point_id, text="Sample text", **extra_payload):
    """Helper to create a mock Qdrant Point/Record with payload."""
    point = MagicMock()
    point.id = point_id
    point.score = 0.95
    payload = {"text": text, "source_file": "/docs/test.pdf", "file_type": ".pdf"}
    payload.update(extra_payload)
    point.payload = payload
    return point


# ---------------------------------------------------------------------------
# get_chunks
# ---------------------------------------------------------------------------
class TestGetChunks:
    def test_retrieves_and_formats_chunks_correctly(self, mock_tools_dependencies):
        from tools import get_chunks

        client = mock_tools_dependencies["client"]
        fake_points = [
            _make_fake_point(1, "First Chunk Text", pages=[1, 2]),
            _make_fake_point(2, "Second Chunk text"),
        ]
        client.retrieve.return_value = fake_points

        result = get_chunks([1, 2])

        assert len(result) == 2
        assert result[0]["text"] == "First Chunk Text"
        assert result[0]["metadata"]["pages"] == [1, 2]
        assert result[0]["metadata"]["source_file"] == "/docs/test.pdf"

        assert "text" not in result[0]["metadata"]

        assert result[1]["text"] == "Second Chunk text"
        assert "pages" not in result[1]["metadata"]

    def test_calls_retrieve_with_correct_parameters(self, mock_tools_dependencies):
        from tools import get_chunks

        client = mock_tools_dependencies["client"]
        client.retrieve.return_value = []

        get_chunks([10, 20, 30])
        client.retrieve.assert_called_once()
        call_kwargs = client.retrieve.call_args.kwargs

        assert call_kwargs["ids"] == [10, 20, 30]
        assert call_kwargs["with_payload"] is True
        assert call_kwargs["with_vectors"] is False

    def test_returns_empty_list_when_no_points_found(self, mock_tools_dependencies):
        from tools import get_chunks

        client = mock_tools_dependencies["client"]
        client.retrieve.return_value = []

        result = get_chunks([999])

        assert result == []

    def test_handles_single_chunk_id(self, mock_tools_dependencies):
        from tools import get_chunks

        client = mock_tools_dependencies["client"]
        client.retrieve.return_value = [_make_fake_point(5, "Only chunk")]

        result = get_chunks([5])

        assert len(result) == 1
        assert result[0]["text"] == "Only chunk"



# ---------------------------------------------------------------------------
# query_search
# ---------------------------------------------------------------------------
class TestQuerySearch:
    def test_performs_hybrid_search_and_formats_results(self, mock_tools_dependencies):
        from tools import query_search
        import numpy as np

        dense_model = mock_tools_dependencies["dense_model"]
        sparse_model = mock_tools_dependencies["sparse_model"]
        client = mock_tools_dependencies["client"]

        dense_model.embed.return_value = iter([[0.1] * 384])

        fake_sparse = MagicMock()
        fake_sparse.indices = np.array([0, 1, 2])
        fake_sparse.values = np.array([0.5, 0.3, 0.2])
        sparse_model.embed.return_value = iter([fake_sparse])

        fake_hits = [
            _make_fake_point("c1", "Top result", pages=[1]),
            _make_fake_point("c2", "Second result")
        ]
        fake_response = MagicMock()
        fake_response.points = fake_hits
        client.query_points.return_value = fake_response

        results = query_search("test query", top_k = 3)

        assert len(results) == 2
        assert results[0]["chunk_id"] == "c1"
        assert results[0]["score"] == 0.95
        assert results[0]["text"] == "Top result"
        assert results[0]["metadata"]["pages"] == [1]
        assert results[1]["chunk_id"] == "c2"

    def test_uses_rrf_fusion_with_prefetch(self, mock_tools_dependencies):
        from tools import query_search
        from qdrant_client import models
        import numpy as np

        dense_model = mock_tools_dependencies["dense_model"]
        sparse_model = mock_tools_dependencies["sparse_model"]
        client = mock_tools_dependencies["client"]

        dense_model.embed.return_value = iter([[0.1] * 384])
        fake_sparse = MagicMock()
        fake_sparse.indices = np.array([0])
        fake_sparse.values = np.array([1.0])
        sparse_model.embed.return_value = iter([fake_sparse])

        fake_response = MagicMock()
        fake_response.points = []
        client.query_points.return_value = fake_response

        query_search("Fusion test", top_k = 5)

        call_kwargs = client.query_points.call_args.kwargs

        assert isinstance(call_kwargs["query"], models.FusionQuery)
        assert call_kwargs["query"].fusion == models.Fusion.RRF
        assert call_kwargs["limit"] == 5

        prefetches = call_kwargs["prefetch"]
        assert len(prefetches) == 2
        assert prefetches[0].using == "dense"
        assert prefetches[0].limit == 10  # top_k * 2
        assert prefetches[1].using == "sparse"
        assert prefetches[1].limit == 10

    def test_default_top_k_is_five(self, mock_tools_dependencies):
        from tools import query_search
        import numpy as np

        dense_model = mock_tools_dependencies["dense_model"]
        sparse_model = mock_tools_dependencies["sparse_model"]
        client = mock_tools_dependencies["client"]

        dense_model.embed.return_value = iter([[0.1] * 384])
        fake_sparse = MagicMock()
        fake_sparse.indices = np.array([0])
        fake_sparse.values = np.array([1.0])
        sparse_model.embed.return_value = iter([fake_sparse])

        fake_response = MagicMock()
        fake_response.points = []
        client.query_points.return_value = fake_response

        query_search("default test")

        call_kwargs = client.query_points.call_args.kwargs
        assert call_kwargs["limit"] == 5


# ---------------------------------------------------------------------------
# search_and_read
# ---------------------------------------------------------------------------
class TestSearchAndRead:
    @patch("bs4.BeautifulSoup")
    @patch("requests.get")
    @patch("ddgs.DDGS")
    def test_successful_search_and_content_extraction(self, mock_ddgs_cls, mock_get, mock_bs):
        from tools import search_and_read

        mock_ddgs_instance = MagicMock()
        mock_ddgs_instance.__enter__ = MagicMock(return_value=mock_ddgs_instance)
        mock_ddgs_instance.__exit__ = MagicMock(return_value = False)
        mock_ddgs_instance.text.return_value = [
            {"title": "Test Article", "href": "https://example.com/article"},
        ]
        mock_ddgs_cls.return_value = mock_ddgs_instance

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "<html><body><p>First paragraph.</p><p>Second paragraph.</p></body></html>"
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        mock_soup_instance = MagicMock()
        p1 = MagicMock()
        p1.get_text.return_value = "First paragraph."
        p2 = MagicMock()
        p2.get_text.return_value = "Second paragraph."
        mock_soup_instance.find_all.return_value = [p1, p2]
        mock_bs.return_value = mock_soup_instance

        result = search_and_read("test query", max_results=2)
        parsed = json.loads(result)

        assert isinstance(parsed, list)
        assert len(parsed) == 1
        assert parsed[0]["title"] == "Test Article"
        assert parsed[0]["url"] == "https://example.com/article"
        assert "First paragraph." in parsed[0]["content"]
        assert "Second paragraph." in parsed[0]["content"]
        assert "error" not in parsed[0]

    @patch("bs4.BeautifulSoup")
    @patch("requests.get")
    @patch("ddgs.DDGS")
    def test_truncates_content_at_300_words(self, mock_ddgs_cls, mock_get, mock_bs):
        from tools import search_and_read

        mock_ddgs_instance = MagicMock()
        mock_ddgs_instance.__enter__ = MagicMock(return_value=mock_ddgs_instance)
        mock_ddgs_instance.__exit__ = MagicMock(return_value=False)
        mock_ddgs_instance.text.return_value = [
            {"title": "Long Article", "href": "https://example.com/long"}
        ]
        mock_ddgs_cls.return_value = mock_ddgs_instance

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "<html><body><p>placeholder</p></body></html>"
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        long_text = " ".join([f"word{i}" for i in range(350)])
        mock_p = MagicMock()
        mock_p.get_text.return_value = long_text
        mock_soup_instance = MagicMock()
        mock_soup_instance.find_all.return_value = [mock_p]
        mock_bs.return_value = mock_soup_instance

        result = search_and_read("long query")
        parsed = json.loads(result)

        content = parsed[0]["content"]
        assert content.endswith("...")
        word_count = len(content.rstrip(".").split())
        assert word_count <= 301

    @patch("requests.get")
    @patch("ddgs.DDGS")
    def test_handles_http_error_gracefully(self, mock_ddgs_cls, mock_get):
        from tools import search_and_read
        import requests as real_requests

        mock_ddgs_instance = MagicMock()
        mock_ddgs_instance.__enter__ = MagicMock(return_value=mock_ddgs_instance)
        mock_ddgs_instance.__exit__ = MagicMock(return_value=False)
        mock_ddgs_instance.text.return_value = [
            {"title": "Broken Page", "href": "https://example.com/broken"},
        ]
        mock_ddgs_cls.return_value = mock_ddgs_instance

        mock_get.side_effect = real_requests.RequestException("Connection timeout")

        result = search_and_read("broken query")
        parsed = json.loads(result)

        assert len(parsed) == 1
        assert parsed[0]["title"] == "Broken Page"
        assert parsed[0]["url"] == "https://example.com/broken"
        assert "error" in parsed[0]
        assert "Failed to fetch content" in parsed[0]["error"]

    @patch("ddgs.DDGS")
    def test_handles_ddgs_failure_with_error_json(self, mock_ddgs_cls):
        from tools import search_and_read

        mock_ddgs_cls.side_effect = Exception("DDGS rate limited")

        result = search_and_read("failing query")
        parsed = json.loads(result)

        assert isinstance(parsed, dict)
        assert "error" in parsed
        assert "Search workflow failed" in parsed["error"]

    @patch("bs4.BeautifulSoup")
    @patch("requests.get")
    @patch("ddgs.DDGS")
    def test_skips_results_without_href(self, mock_ddgs_cls, mock_get, mock_bs):
        from tools import search_and_read

        mock_ddgs_instance = MagicMock()
        mock_ddgs_instance.__enter__ = MagicMock(return_value=mock_ddgs_instance)
        mock_ddgs_instance.__exit__ = MagicMock(return_value=False)
        mock_ddgs_instance.text.return_value = [
            {"title": "No URL Result"},  # Missing 'href'
            {"title": "Valid Result", "href": "https://example.com/valid"},
        ]
        mock_ddgs_cls.return_value = mock_ddgs_instance

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "<html><body><p>Valid content.</p></body></html>"
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        mock_soup_instance = MagicMock()
        mock_p = MagicMock()
        mock_p.get_text.return_value = "Valid content."
        mock_soup_instance.find_all.return_value = [mock_p]
        mock_bs.return_value = mock_soup_instance

        result = search_and_read("mixed query")
        parsed = json.loads(result)

        assert len(parsed) == 1
        assert parsed[0]["title"] == "Valid Result"

    @patch("ddgs.DDGS")
    def test_default_max_results_is_three(self, mock_ddgs_cls):
        from tools import search_and_read

        mock_ddgs_instance = MagicMock()
        mock_ddgs_instance.__enter__ = MagicMock(return_value=mock_ddgs_instance)
        mock_ddgs_instance.__exit__ = MagicMock(return_value=False)
        mock_ddgs_instance.text.return_value = []
        mock_ddgs_cls.return_value = mock_ddgs_instance

        search_and_read("default test")

        mock_ddgs_instance.text.assert_called_once_with("default test", max_results=3)


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", __file__]))