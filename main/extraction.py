from dataclasses import dataclass
from pathlib import Path
from dataunit import ExtractionUnit

# ====== HELPER FUNCTIONS ======

def extract_document(file_path: str):
    """
    Route a document file to the appropriate format-specific extraction handler.
    
    Inspects the file extension and delegates the parsing and chunking process 
    to the corresponding internal function. All extraction routines return a 
    standardized list of ExtractionUnit objects.

    Args:
        file_path (str): The path to the document file to be extracted.

    Returns:
        list[ExtractionUnit]: A list of processed text chunks with metadata.
        
    Raises:
        ValueError: If the file extension is not supported.
    """
    import nltk
    extension = Path(file_path).suffix.lower()

    # Route to the correct handler based on the normalized file extension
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
    """
    Merge consecutive sentence records that fall below a minimum word count.
    
    Prevents the creation of excessively tiny, fragmented chunks by appending 
    short sentences to the preceding sentence record. If the very first sentence 
    is short, it remains standalone since there is no predecessor to merge into.

    Args:
        sentence_records (list[dict]): A list of dictionaries, each containing 
            at least a "sentence" key.
        min_words (int, optional): The minimum word threshold required for a 
            sentence to remain standalone. Defaults to 8.

    Returns:
        list[dict]: The consolidated list of sentence records.
    """
    merged = []
    
    for record in sentence_records:
        word_count = len(record["sentence"].split())
        
        # If the current sentence is too short and we have a previous record to attach it to,
        # append it to the last merged sentence with a space separator
        if word_count < min_words and merged:
            merged[-1]["sentence"] += " " + record["sentence"]
        else:
            # Otherwise, start a new sentence record
            merged.append(record)

    return merged


def _clean_hidden_unicode(text: str) -> str:
    """
    Strip invisible/hidden unicode characters, normalize spacing, and clean 
    common extraction artifacts from PDFs, Word docs, PowerPoint slides, and TXT files.

    Args:
        text (str): The raw text string to be cleaned.

    Returns:
        str: The sanitized text with normalized whitespace and no hidden characters.
    """
    if not text:
        return ""

    # List of common invisible characters that disrupt text processing and embeddings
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

    # Replace non-breaking spaces with standard spaces, and strip all other hidden chars
    for ch in hidden_chars:
        if ch == "\xa0":
            text = text.replace(ch, " ")
        else:
            text = text.replace(ch, "")

    # Normalize all whitespace (newlines, tabs, multiple spaces) into single spaces
    text = " ".join(text.split())

    return text


def _build_chunks(sentence_records, max_tokens = 220):
    """
    Group sequential sentence records into larger text chunks based on a word/token budget.
    
    Iterates through the sentences, accumulating them until the word count reaches 
    the specified limit, then finalizes the chunk. Captures metadata such as page 
    numbers or slide numbers if present in the source records.

    Args:
        sentence_records (list[dict]): The list of sentence dictionaries to group.
        max_tokens (int, optional): The approximate maximum word count per chunk. 
            Defaults to 220.

    Returns:
        list[dict]: A list of finalized chunk dictionaries containing text and metadata.
    """

    # --- Helper Function^2 ---
    def _finalize_chunk(records):
        """
        Compile a list of sentence records into a single chunk dictionary.
        Extracts unique page/slide numbers and captures boundary sentences for context.
        """
        # Join all sentences in the current buffer into a single text block
        text = " ".join(r["sentence"] for r in records)
        
        # Extract and deduplicate page and slide numbers from the constituent records
        pages = sorted(set(r["page_number"] for r in records if "page_number" in r and r["page_number"] is not None))
        slides = sorted(set(r["slide_num"] for r in records if "slide_num" in r and r["slide_num"] is not None))

        # Build the base chunk data with boundary sentences (used later for topic mapping)
        chunk_data = {
            "text": text,
            "first_sentence": text[:110],
            "last_sentence": text[-110:],
        }

        # Attach optional pagination metadata if applicable
        if pages:
            chunk_data["pages"] = pages
        if slides:
            chunk_data["slides"] = slides

        return chunk_data

    chunks = []
    current_records = []
    current_word_count = 0

    # Accumulate sentences until the token budget is exhausted
    for i, record in enumerate(sentence_records):

        current_records.append(record)
        current_word_count += len(record["sentence"].split())

        # If the budget is met or exceeded, finalize the chunk and reset the buffer
        if current_word_count >= max_tokens:
            chunks.append(_finalize_chunk(current_records))
            current_records = []
            current_word_count = 0

    # Catch any remaining sentences that didn't fill a complete chunk
    if current_records:
        chunks.append(_finalize_chunk(current_records))

    return chunks


def _build_extraction_units(chunks, source_file, extension: str):
    """
    Convert raw chunk dictionaries into standardized ExtractionUnit objects.
    
    Assigns a unique sequential ID to each chunk and packages the text and 
    metadata into the dataclass format expected by the RAG ingestion pipeline.

    Args:
        chunks (list[dict]): The list of finalized chunk dictionaries.
        source_file (str): The original file path of the source document.
        extension (str): The file extension (e.g., ".pdf", ".docx").

    Returns:
        list[ExtractionUnit]: A list of fully populated ExtractionUnit objects.
    """
    units = []
    
    # Enumerate chunks to assign a deterministic, zero-indexed chunk_id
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
        
        # Append optional pagination metadata to the unit if it exists in the chunk
        if chunk.get("pages"):
            unit.metadata["pages"] = chunk["pages"]
        if chunk.get("slides"):
            unit.metadata["slides"] = chunk["slides"]

        units.append(unit)

    return units


# ====== FILE EXTRACTION ROUTINES ======

def _extract_pdf(file_path: str, nltk) -> list[ExtractionUnit]:
    """
    Extract, clean, and chunk text from a PDF document using PyMuPDF (fitz).
    
    Reads the document page by page, preserving page numbers in the metadata. 
    Sentences are tokenized, merged if too short, cleaned of hidden unicode, 
    and finally grouped into chunks.

    Args:
        file_path (str): The path to the PDF file.
        nltk: The initialized NLTK module used for sentence tokenization.

    Returns:
        list[ExtractionUnit]: A list of processed ExtractionUnit objects.
    """
    import fitz

    # Open the PDF and extract raw text page by page
    doc = fitz.open(file_path)
    pages = []
    for page_num, page in enumerate(doc, start=1):
        page_text = page.get_text()
        # Initial whitespace normalization at the page level
        page_text = " ".join(page_text.split())
        pages.append((page_num, page_text))
    doc.close()

    # Tokenize the page texts into individual sentences, tracking the source page number
    sentence_records = []
    for page_num, page_text in pages:
        sentences = nltk.sent_tokenize(page_text)
        for sentence in sentences:
            sentence_records.append({
                "sentence": sentence,
                "page_number": page_num
            })

    # Merge fragmented sentences, clean invisible artifacts, and build final chunks
    sentence_records = _merge_short_sentences(sentence_records, min_words = 20)
    sentence_records = [
        {**r, "sentence": _clean_hidden_unicode(r["sentence"])}
        for r in sentence_records
    ]

    chunks = _build_chunks(sentence_records)
    units = _build_extraction_units(chunks, file_path, ".pdf")

    return units


def _extract_doc(file_path: str, nltk) -> list[ExtractionUnit]:
    """
    Extract, clean, and chunk text from a Word document (.docx/.doc) using python-docx.
    
    Iterates through the document's XML structure to preserve the reading order 
    of both paragraphs and table cells. Text is tokenized, merged, cleaned, 
    and chunked without page-level metadata (as Word reflows text dynamically).

    Args:
        file_path (str): The path to the Word document.
        nltk: The initialized NLTK module used for sentence tokenization.

    Returns:
        list[ExtractionUnit]: A list of processed ExtractionUnit objects.
    """
    from docx import Document
    from docx.document import Document as DocumentClass
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    # Helper to iterate through document blocks in strict reading order,
    # capturing both standard paragraphs and table contents seamlessly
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

    # Extract text from all structural blocks, normalizing whitespace
    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if text:
                clean_text = " ".join(text.split())
                all_paragraph_texts.append(clean_text)
        elif isinstance(block, Table):
            # Iterate through table rows and cells to capture tabular data
            for row in block.rows:
                for cell in row.cells:
                    text = cell.text.strip()
                    if text:
                        clean_text = " ".join(text.split())
                        all_paragraph_texts.append(clean_text)

    # Tokenize the collected blocks into sentences
    sentence_records = []
    for para_text in all_paragraph_texts:
        sentences = nltk.sent_tokenize(para_text)
        for sentence in sentences:
            sentence_records.append({"sentence": sentence})

    # Merge, clean, and chunk the sentence records
    sentence_records = _merge_short_sentences(sentence_records, min_words=8)
    sentence_records = [
        {**r, "sentence": _clean_hidden_unicode(r["sentence"])}
        for r in sentence_records
    ]

    chunks = _build_chunks(sentence_records)
    units = _build_extraction_units(chunks, file_path, ".docx")

    return units


def _extract_txt(file_path: str, nltk) -> list[ExtractionUnit]:
    """
    Extract, clean, and chunk text from a plain text (.txt) file.
    
    Reads the file line by line, ignoring blank lines. Text is tokenized, 
    merged, cleaned, and chunked without pagination metadata.

    Args:
        file_path (str): The path to the text file.
        nltk: The initialized NLTK module used for sentence tokenization.

    Returns:
        list[ExtractionUnit]: A list of processed ExtractionUnit objects.
    """
    # Read all lines from the file, preserving line breaks as paragraph delimiters
    with open(file_path, "r", encoding="utf-8") as f:
        paragraphs = f.read().splitlines()

    sentence_records = []
    
    # Process each non-empty line as a distinct paragraph
    for para in paragraphs:
        cleaned_para = para.strip()
        if not cleaned_para:
            continue

        # Tokenize the paragraph into sentences
        sentences = nltk.sent_tokenize(cleaned_para)

        for sentence in sentences:
            clean_sentence = " ".join(sentence.split())
            sentence_records.append({
                "sentence": clean_sentence
            })

    # Merge short sentences, clean hidden unicode, and build chunks
    sentence_records = _merge_short_sentences(sentence_records, min_words=8)
    sentence_records = [
        {**r, "sentence": _clean_hidden_unicode(r["sentence"])}
        for r in sentence_records
    ]

    chunks = _build_chunks(sentence_records)
    units = _build_extraction_units(chunks, file_path, ".txt")

    return units


def _extract_pptx(file_path: str, nltk) -> list[ExtractionUnit]:
    """
    Extract, clean, and chunk text from a PowerPoint presentation (.pptx/.ppt).
    
    Iterates through slides sequentially, sorting text shapes by their spatial 
    position (top-to-bottom, left-to-right) to preserve reading order. Handles 
    both standard text frames and tables, tracking the source slide number.

    Args:
        file_path (str): The path to the PowerPoint file.
        nltk: The initialized NLTK module used for sentence tokenization.

    Returns:
        list[ExtractionUnit]: A list of processed ExtractionUnit objects.
    """
    from pptx import Presentation
    prs = Presentation(file_path)

    sentence_records = []
    
    # Process each slide, keeping track of the 1-indexed slide number
    for slide_idx, slide in enumerate(prs.slides, start=1):
        slide_text_blocks = []

        # Sort shapes by vertical then horizontal position to approximate reading order
        sorted_shapes = sorted(slide.shapes, key = lambda s: (s.top or 0, s.left or 0))

        for shape in sorted_shapes:
            # Extract text from standard text boxes
            if shape.has_text_frame and shape.text.strip():
                clean_shape_text = " ".join(shape.text.split())
                slide_text_blocks.append(clean_shape_text)

            # Extract text from embedded tables row by row, cell by cell
            elif shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            clean_cell_text = " ".join(cell.text.split())
                            slide_text_blocks.append(clean_cell_text)

        # Combine all text blocks on the slide into a single string
        slide_text = " ".join(slide_text_blocks).strip()

        if not slide_text:
            continue

        # Tokenize the aggregated slide text into sentences
        sentences = nltk.sent_tokenize(slide_text)

        for sentence in sentences:
            clean_sentence = " ".join(sentence.split())
            sentence_records.append({
                "sentence": clean_sentence,
                "slide_num": slide_idx 
            })

    # Merge, clean, and chunk the slide sentences
    sentence_records = _merge_short_sentences(sentence_records, min_words=8)
    sentence_records = [
        {**r, "sentence": _clean_hidden_unicode(r["sentence"])}
        for r in sentence_records
    ]

    # Handle edge case where the presentation contains no extractable text
    if not sentence_records:
        return []

    chunks = _build_chunks(sentence_records)
    units = _build_extraction_units(chunks, file_path, ".pptx")

    return units