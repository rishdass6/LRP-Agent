


from dataclasses import dataclass
from pathlib import Path

import numpy as np
from RAG import dense_model as model

from dataunit import ExtractionUnit

# ========== HELPER FUNCTIONS ==========
def extract_document(file_path: str):
    import nltk
    extension = Path(file_path).suffix.lower()

    if extension == '.pdf':
        result = _extract_pdf(file_path, nltk)
    elif extension == '.docx' or extension == '.doc':
        result = _extract_doc(file_path, nltk)
    elif extension == '.txt':
        result = _extract_txt(file_path, nltk)
    elif extension == '.pptx' or extension == '.ppt':
        result = _extract_pptx(file_path, nltk)
    else:
        raise ValueError("Unsupported File Extension")

    return result

def _merge_short_sentences(sentence_records, min_words = 8):
    merged = []
    for record in sentence_records:
        word_count = len(record["sentence"].split())
        if word_count < min_words and merged:
            merged[-1]["sentence"] += " " + record["sentence"]
        else:
            merged.append(record)

    return merged

def _clean_hidden_unicode(text: str) -> str:
    """
    Strips invisible/hidden unicode characters, normalizes spacing, 
    and cleans common artifacts from PDFs, Word docs, PowerPoint slides, and TXT files.
    """
    if not text:
        return ""

    hidden_chars = [
        "\u200b",  # zero-width space (common in PDFs/Word bullet points)
        "\u200c",  # zero-width non-joiner
        "\u200d",  # zero-width joiner
        "\ufeff",  # byte order mark / zero-width no-break space
        "\xa0",    # non-breaking space (PDFs, Word, web scrapes)
        "\u00ad",  # soft hyphen (Word/PowerPoint line-wrap artifacts)
        "\u200e",  # left-to-right mark (common in copied text/TXT files)
        "\u200f",  # right-to-left mark
        "\ufeff"   # Byte Order Mark for .txt
    ]

    for ch in hidden_chars:
        if ch == "\xa0":
            text = text.replace(ch, " ")
        else:
            text = text.replace(ch, "")


    text = " ".join(text.split())

    return text

def _find_semantic_boundaries(embeddings, window_size = 4, percentile = 10):
    similarities = []

    if len(embeddings) == 0:
        raise ValueError("No Embeddings Found")

    for i in range(window_size, len(embeddings) - window_size):
        before_window = embeddings[i - window_size: i]
        after_window = embeddings[i:i + window_size]

        before_avg = np.mean(before_window, axis = 0)
        after_avg = np.mean(after_window, axis = 0)

        similarity = np.dot(before_avg, after_avg) / (np.linalg.norm(before_avg) * np.linalg.norm(after_avg))
        similarities.append(similarity)

    if not similarities:
        return []

    threshold = np.percentile(similarities, percentile)

    boundary_indices = []
    for idx, sim in enumerate(similarities):
        if sim < threshold:
            boundary_indices.append(idx + window_size)

    return boundary_indices

def _build_chunks(sentence_records, boundary_indices, max_tokens = 220):

    # --- Helper Function^2 ---
    def _finalize_chunk(records):
        text = " ".join(r["sentence"] for r in records)
        pages = sorted(set(r["page_number"] for r in records if "page_number" in r and r["page_number"] is not None))
        slides = sorted(set(r["slide_num"] for r in records if "slide_num" in r and r["slide_num"] is not None))

        chunk_data = {
            "text": text,
            "first_sentence": text[:130],
            "last_sentence": text[-130:],
        }

        if pages:
            chunk_data["pages"] = pages
        if slides:
            chunk_data["slides"] = slides

        return chunk_data

    boundary_set = set(boundary_indices)

    chunks = []
    current_records = []
    current_word_count = 0

    for i, record in enumerate(sentence_records):
        if i in boundary_set and current_records:
            chunks.append(_finalize_chunk(current_records))
            current_records = []
            current_word_count = 0

        current_records.append(record)
        current_word_count += len(record["sentence"].split())

        if current_word_count >= max_tokens:
            chunks.append(_finalize_chunk(current_records))
            current_records = []
            current_word_count = 0

    if current_records:
        chunks.append(_finalize_chunk(current_records))

    return chunks

def _build_extraction_units(chunks, source_file, extension: str):
    units = []
    for chunk_id, chunk in enumerate(chunks):
        unit = ExtractionUnit(
            text=chunk["text"],
            metadata={
                "chunk_id": chunk_id,
                "first_sentence": chunk["first_sentence"],
                "last_sentence": chunk["last_sentence"],
                "source_file": source_file,
                "file_type": extension
            }
        )
        if chunk.get("pages"):
            unit.metadata["pages"] = chunk["pages"]
        if chunk.get("slides"):
            unit.metadata["slides"] = chunk["slides"]

        units.append(unit)

    return units

# ======================================

# =========== MAIN FUNCTIONS ===========

def _extract_pdf(file_path: str, nltk) -> list[ExtractionUnit]:
    import fitz

    doc = fitz.open(file_path)
    pages = []
    for page_num, page in enumerate(doc, start=1):
        page_text = page.get_text()
        page_text = " ".join(page_text.split())
        pages.append((page_num, page_text))
    doc.close()

    sentence_records = []
    for page_num, page_text in pages:
        sentences = nltk.sent_tokenize(page_text)
        for sentence in sentences:
            sentence_records.append({
                "sentence": sentence,
                "page_number": page_num
            })

    sentence_records = _merge_short_sentences(sentence_records, min_words = 20)
    sentence_texts = [_clean_hidden_unicode(r["sentence"]) for r in sentence_records]

    #embeddings = model.encode(sentence_texts) 
    embeddings = np.array(list(model.embed(sentence_texts)))

    boundary_indices = _find_semantic_boundaries(embeddings)
    chunks = _build_chunks(sentence_records, boundary_indices)
    units = _build_extraction_units(chunks, file_path, ".pdf")

    return units

def _extract_doc(file_path: str, nltk) -> list[ExtractionUnit]:
    from docx import Document
    from docx.document import Document as DocumentClass
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    def iter_block_items(parent):
        if isinstance(parent, DocumentClass):
            parent_elm = parent.element.body
        else:
            raise ValueError("Expected a Document Object")

        for child in parent_elm.iterchildren():
            if isinstance(child, CT_P):
                yield Paragraph(child, parent)
            elif isinstance(child, CT_Tbl):
                yield Table(child, parent)

    doc = Document(file_path)
    all_paragraph_texts = []

    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if text:
                clean_text = " ".join(text.split())
                all_paragraph_texts.append(clean_text)
            elif isinstance(block, Table):
                for row in block.rows:
                    for cell in row.cells:
                        text = cell.text.strip()
                        if text:
                            clean_text = " ".join(text.split())
                            all_paragraph_texts.append(clean_text)


    sentence_records = []
    for para_text in all_paragraph_texts:
        sentences = nltk.sent_tokenize(para_text)
        for sentence in sentences:
            sentence_records.append({"sentence": sentence})

    sentence_records = _merge_short_sentences(sentence_records, min_words=8)
    sentence_texts = [_clean_hidden_unicode(r["sentence"]) for r in sentence_records]

    #embeddings = model.encode(sentence_texts)
    embeddings = np.array(list(model.embed(sentence_texts)))

    boundary_indices = _find_semantic_boundaries(embeddings)
    chunks = _build_chunks(sentence_records, boundary_indices)
    units = _build_extraction_units(chunks, file_path, ".docx")

    return units


def _extract_txt(file_path: str, nltk) -> list[ExtractionUnit]:
    with open(file_path, "r", encoding="utf-8") as f:
        paragraphs = f.read().splitlines()

    sentence_records = []
    for para in paragraphs:
        cleaned_para = para.strip()
        if not cleaned_para:
            continue

        sentences = nltk.sent_tokenize(cleaned_para)

        for sentence in sentences:
            clean_sentence = " ".join(sentence.split())
            sentence_records.append({
                "sentence": clean_sentence
            })

    sentence_records = _merge_short_sentences(sentence_records, min_words=8)
    sentence_texts = [_clean_hidden_unicode(r["sentence"]) for r in sentence_records]

    embeddings = np.array(list(model.embed(sentence_texts)))

    boundary_indices = _find_semantic_boundaries(embeddings)
    chunks = _build_chunks(sentence_records, boundary_indices)
    units = _build_extraction_units(chunks, file_path, ".txt")

    return units


def _extract_pptx(file_path: str, nltk) -> list[ExtractionUnit]:
    from pptx import Presentation
    prs = Presentation(file_path)


    sentence_records = []
    for slide_idx, slide in enumerate(prs.slides, start=1):
        slide_text_blocks = []

        sorted_shapes = sorted(slide.shapes, key = lambda s: (s.top or 0, s.left or 0))

        for shape in sorted_shapes:
            if shape.has_text_frame and shape.text.strip():
                clean_shape_text = " ".join(shape.text.split())
                slide_text_blocks.append(clean_shape_text)

            elif shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            clean_cell_text = " ".join(cell.text.split())
                            slide_text_blocks.append(clean_cell_text)

        slide_text = " ".join(slide_text_blocks).strip()

        if not slide_text:
            continue

        sentences = nltk.sent_tokenize(slide_text)

        for sentence in sentences:
            clean_sentence = " ".join(sentence.split())
            sentence_records.append({
                "sentence": clean_sentence,
                "slide_num": slide_idx 
            })

    sentence_records = _merge_short_sentences(sentence_records, min_words=8)
    sentence_texts = [_clean_hidden_unicode(r["sentence"]) for r in sentence_records]

    if not sentence_texts:
        return []

    embeddings = np.array(list(model.embed(sentence_texts)))

    boundary_indices = _find_semantic_boundaries(embeddings)
    chunks = _build_chunks(sentence_records, boundary_indices)
    units = _build_extraction_units(chunks, file_path, ".pptx")

    return units
    


# def main(file_path: str):
#     result = extract_document(file_path)
#     # for unit in result:
#     #     print(f"{unit}\n")

# if __name__ == "__main__":
#     file_pdf_1 = "documents/Chapter 1_ Prompt Chaining.pdf"
#     file_pdf_2 = "documents/Rough Draft.pdf"

#     file_docx_1 = "documents/Chapter 1_ Prompt Chaining.docx"
#     file_docx_2 = "documents/Rough Draft.docx"

#     file_txt_1 = "documents/Chapter 1_ Prompt Chaining.txt"
#     file_txt_2 = "documents/Rough Draft.txt"

#     file_pptx_1 = "documents/The Journal and Diary Keeping.pptx"

#     main(file_pptx_1)



