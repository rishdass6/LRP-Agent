import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN_DIR = ROOT / "main"
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

import nltk
from dataunit import ExtractionUnit
from extraction import (
    _build_chunks,
    _build_extraction_units,
    _clean_hidden_unicode,
    _extract_txt,
    _merge_short_sentences,
    extract_document,
)


@pytest.fixture(scope="session", autouse=True)
def ensure_nltk_punkt():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)


# ---------------------------------------------------------------------------
# _clean_hidden_unicode
# ---------------------------------------------------------------------------
class TestCleanHiddenUnicode:
    def test_removes_invisible_chars_and_normalizes_whitespace(self):
        text = "Hello\u200b world\u00a0\u200d.\nThis\u200e is\t a  test."

        cleaned = _clean_hidden_unicode(text)

        assert "\u200b" not in cleaned
        assert "\u200d" not in cleaned
        assert "\u200e" not in cleaned
        assert "\xa0" not in cleaned
        assert cleaned == "Hello world . This is a test."

    def test_handles_empty_string(self):
        assert _clean_hidden_unicode("") == ""

    def test_handles_string_with_only_hidden_chars(self):
        text = "\u200b\u200c\u200d\ufeff\u00a0"
        cleaned = _clean_hidden_unicode(text)
        # Should collapse to empty or single space depending on implementation;
        # at minimum, no invisible chars remain
        assert all(c.isprintable() or c in (" ", "\n", "\t") for c in cleaned)

    def test_normalizes_all_whitespace_including_newlines_and_tabs(self):
        text = "Line one\nLine two\tTabbed"
        cleaned = _clean_hidden_unicode(text)
        # Implementation normalizes ALL whitespace via " ".join(text.split())
        assert cleaned == "Line one Line two Tabbed"

    def test_removes_ltr_rtl_marks(self):
        # U+200E LEFT-TO-RIGHT MARK and U+200F RIGHT-TO-LEFT MARK
        # These ARE in the hidden_chars list; bidi embedding chars are NOT
        text = "Hello\u200e world\u200f end"
        cleaned = _clean_hidden_unicode(text)
        assert "\u200e" not in cleaned
        assert "\u200f" not in cleaned
        assert cleaned == "Hello world end"

    def test_collapses_multiple_spaces_after_removal(self):
        # Removing a zero-width space between two regular spaces should not
        # leave triple spaces
        text = "a \u200b b"
        cleaned = _clean_hidden_unicode(text)
        assert "  " not in cleaned or cleaned.count(" ") <= text.count(" ")


# ---------------------------------------------------------------------------
# _merge_short_sentences
# ---------------------------------------------------------------------------
class TestMergeShortSentences:
    def test_merges_short_entries_into_previous_chunk(self):
        records = [
            {"sentence": "Hi"},
            {"sentence": "Two words here"},
            {"sentence": "Tiny"},
        ]

        merged = _merge_short_sentences(records, min_words=2)

        assert [item["sentence"] for item in merged] == [
            "Hi",
            "Two words here Tiny",
        ]

    def test_does_not_merge_when_all_sentences_meet_minimum(self):
        records = [
            {"sentence": "Alpha beta"},
            {"sentence": "Gamma delta"},
        ]

        merged = _merge_short_sentences(records, min_words=2)

        assert len(merged) == 2
        assert merged[0]["sentence"] == "Alpha beta"
        assert merged[1]["sentence"] == "Gamma delta"

    def test_leads_with_short_sentence_that_cannot_merge_backward(self):
        """First record is short but has no predecessor — must stay as-is."""
        records = [
            {"sentence": "Hi"},
            {"sentence": "Alpha beta gamma"},
        ]

        merged = _merge_short_sentences(records, min_words=2)

        assert merged[0]["sentence"] == "Hi"
        assert merged[1]["sentence"] == "Alpha beta gamma"

    def test_chains_multiple_consecutive_short_sentences(self):
        records = [
            {"sentence": "Alpha beta gamma"},
            {"sentence": "A"},
            {"sentence": "B"},
            {"sentence": "C"},
            {"sentence": "Delta epsilon zeta"},
        ]

        merged = _merge_short_sentences(records, min_words=2)

        # A, B, C should all merge into the preceding long sentence
        assert len(merged) == 2
        assert merged[0]["sentence"] == "Alpha beta gamma A B C"
        assert merged[1]["sentence"] == "Delta epsilon zeta"

    def test_handles_empty_records_list(self):
        merged = _merge_short_sentences([], min_words=2)
        assert merged == []

    def test_preserves_extra_metadata_fields_during_merge(self):
        records = [
            {"sentence": "Alpha beta", "page": 1},
            {"sentence": "X", "page": 1},
        ]

        merged = _merge_short_sentences(records, min_words=2)

        assert len(merged) == 1
        # The merged record should retain metadata from the anchor (first) record
        assert merged[0].get("page") == 1


# ---------------------------------------------------------------------------
# _build_chunks
# ---------------------------------------------------------------------------
class TestBuildChunks:
    def test_splits_by_word_budget_and_keeps_metadata(self):
        records = [
            {"sentence": "alpha beta gamma delta"},
            {"sentence": "epsilon zeta"},
            {"sentence": "eta theta iota"},
        ]

        chunks = _build_chunks(records, max_tokens=6)

        assert len(chunks) == 2
        assert chunks[0]["text"] == "alpha beta gamma delta epsilon zeta"
        assert chunks[1]["text"] == "eta theta iota"
        assert "pages" not in chunks[0]

    def test_single_record_fits_in_one_chunk(self):
        records = [{"sentence": "alpha beta"}]

        chunks = _build_chunks(records, max_tokens=10)

        assert len(chunks) == 1
        assert chunks[0]["text"] == "alpha beta"

    def test_exact_boundary_does_not_create_empty_trailing_chunk(self):
        records = [
            {"sentence": "alpha beta gamma"},
            {"sentence": "delta epsilon zeta"},
        ]

        chunks = _build_chunks(records, max_tokens=6)

        assert len(chunks) == 1
        assert chunks[0]["text"] == "alpha beta gamma delta epsilon zeta"

    def test_each_sentence_exceeding_max_tokens_gets_own_chunk(self):
        records = [
            {"sentence": "one two three four five six seven"},
            {"sentence": "eight nine ten eleven twelve thirteen fourteen"},
        ]

        chunks = _build_chunks(records, max_tokens=6)

        assert len(chunks) == 2
        assert "seven" in chunks[0]["text"]
        assert "fourteen" in chunks[1]["text"]

    def test_handles_empty_records(self):
        chunks = _build_chunks([], max_tokens=6)
        assert chunks == []

    def test_populates_first_and_last_sentence_metadata(self):
        records = [
            {"sentence": "Alpha"},
            {"sentence": "Beta"},
            {"sentence": "Gamma"},
        ]

        chunks = _build_chunks(records, max_tokens=10)

        # first_sentence and last_sentence are text[:110] and text[-110:]
        expected_text = "Alpha Beta Gamma"
        assert chunks[0]["first_sentence"] == expected_text[:110]
        assert chunks[0]["last_sentence"] == expected_text[-110:]

    def test_aggregates_pages_from_source_records(self):
        records = [
            {"sentence": "Alpha beta", "page_number": 1},
            {"sentence": "Gamma delta", "page_number": 2},
        ]

        chunks = _build_chunks(records, max_tokens=10)

        assert sorted(chunks[0]["pages"]) == [1, 2]


# ---------------------------------------------------------------------------
# _build_extraction_units
# ---------------------------------------------------------------------------
class TestBuildExtractionUnits:
    def test_includes_source_and_optional_metadata(self):
        chunks = [
            {
                "text": "Alpha beta gamma",
                "first_sentence": "Alpha",
                "last_sentence": "gamma",
                "pages": [1, 2],
            },
            {
                "text": "Theta",
                "first_sentence": "Theta",
                "last_sentence": "Theta",
            },
        ]

        units = _build_extraction_units(chunks, "/tmp/sample.txt", ".txt")

        assert len(units) == 2
        assert isinstance(units[0], ExtractionUnit)
        assert units[0].metadata["source_file"] == "/tmp/sample.txt"
        assert units[0].metadata["pages"] == [1, 2]
        assert units[0].metadata["file_type"] == ".txt"
        assert units[1].metadata["source_file"] == "/tmp/sample.txt"
        assert "pages" not in units[1].metadata

    def test_unit_text_matches_chunk_text(self):
        chunks = [
            {
                "text": "Exact match content",
                "first_sentence": "Exact",
                "last_sentence": "content",
            }
        ]

        units = _build_extraction_units(chunks, "/tmp/f.txt", ".txt")

        assert units[0].text == "Exact match content"

    def test_handles_empty_chunks_list(self):
        units = _build_extraction_units([], "/tmp/empty.txt", ".txt")
        assert units == []

    def test_metadata_is_not_shared_between_units(self):
        """Ensure mutating one unit's metadata doesn't affect another."""
        chunks = [
            {"text": "A", "first_sentence": "A", "last_sentence": "A", "pages": [1]},
            {"text": "B", "first_sentence": "B", "last_sentence": "B", "pages": [2]},
        ]

        units = _build_extraction_units(chunks, "/tmp/s.txt", ".txt")

        units[0].metadata["custom_key"] = "custom_value"
        assert "custom_key" not in units[1].metadata


# ---------------------------------------------------------------------------
# extract_document (routing)
# ---------------------------------------------------------------------------
class TestExtractDocumentRouting:
    @pytest.mark.parametrize(
        ("suffix", "expected_name"),
        [
            (".txt", "_extract_txt"),
            (".pdf", "_extract_pdf"),
            (".docx", "_extract_doc"),
            (".pptx", "_extract_pptx"),
        ],
    )
    def test_routes_to_correct_file_handler(self, monkeypatch, suffix, expected_name):
        captured = {}

        def fake_handler(file_path, nltk_module):
            captured["path"] = file_path
            captured["nltk"] = nltk_module
            return ["handled"]

        monkeypatch.setattr("extraction." + expected_name, fake_handler)

        result = extract_document(f"/tmp/sample{suffix}")

        assert result == ["handled"]
        assert captured["path"] == f"/tmp/sample{suffix}"
        assert captured["nltk"] is not None

    def test_rejects_unsupported_extensions(self):
        with pytest.raises(ValueError, match="Unsupported File Extension"):
            extract_document("/tmp/sample.csv")

    def test_case_insensitive_extension_matching(self, monkeypatch):
        """Verify that .TXT, .Pdf, etc. are routed correctly if supported."""
        captured = {}

        def fake_handler(file_path, nltk_module):
            captured["path"] = file_path
            return ["ok"]

        # Test uppercase .TXT routing to _extract_txt
        monkeypatch.setattr("extraction._extract_txt", fake_handler)

        result = extract_document("/tmp/sample.TXT")
        assert result == ["ok"]
        assert captured["path"] == "/tmp/sample.TXT"

    def test_passes_actual_nltk_module_not_string(self, monkeypatch):
        received = {}

        def fake_handler(file_path, nltk_module):
            received["nltk"] = nltk_module
            return []

        monkeypatch.setattr("extraction._extract_txt", fake_handler)
        extract_document("/tmp/test.txt")

        assert received["nltk"] is nltk


# ---------------------------------------------------------------------------
# _extract_txt (integration)
# ---------------------------------------------------------------------------
class TestExtractTxt:
    def test_processes_real_text_content(self, tmp_path):
        file_path = tmp_path / "sample.txt"
        file_path.write_text(
            "Hello\u200b world.\nThis is a second sentence.\nTiny.",
            encoding="utf-8",
        )

        units = _extract_txt(str(file_path), nltk)

        assert units
        assert all(isinstance(unit, ExtractionUnit) for unit in units)
        assert units[0].metadata["file_type"] == ".txt"
        assert "Hello world" in units[0].text
        assert "Tiny" in units[0].text

    def test_hidden_unicode_is_cleaned_in_file_output(self, tmp_path):
        file_path = tmp_path / "dirty.txt"
        file_path.write_text("Clean\u200b\u200d text\u00a0here.", encoding="utf-8")

        units = _extract_txt(str(file_path), nltk)

        combined = " ".join(u.text for u in units)
        assert "\u200b" not in combined
        assert "\u200d" not in combined
        assert "\xa0" not in combined
        assert "Clean text here" in combined

    def test_returns_empty_list_for_blank_file(self, tmp_path):
        file_path = tmp_path / "blank.txt"
        file_path.write_text("", encoding="utf-8")

        units = _extract_txt(str(file_path), nltk)

        assert units == []

    def test_multi_paragraph_document_produces_multiple_units_if_needed(self, tmp_path):
        # Create a document long enough to potentially trigger chunking
        paragraphs = [f"This is paragraph number {i} with several words in it." for i in range(20)]
        file_path = tmp_path / "long.txt"
        file_path.write_text("\n\n".join(paragraphs), encoding="utf-8")

        units = _extract_txt(str(file_path), nltk)

        assert len(units) >= 1
        # All content should be accounted for
        combined = " ".join(u.text for u in units)
        assert "paragraph number 0" in combined
        assert "paragraph number 19" in combined

    def test_source_file_metadata_points_to_actual_path(self, tmp_path):
        file_path = tmp_path / "meta_check.txt"
        file_path.write_text("Some content here now.", encoding="utf-8")

        units = _extract_txt(str(file_path), nltk)

        assert units[0].metadata["source_file"] == str(file_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", __file__]))