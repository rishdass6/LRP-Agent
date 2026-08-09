from dataclasses import dataclass

@dataclass
class ExtractionUnit:
    """
    The smallest unit of processed text and its associated context.

    Used for storing and processing chunks in vector DB (qdrant) and json dumps (chunk_data)
    """

    text: str                   # Raw text string extracted from the document
    metadata: dict              # Contextual data about the extraction source. 
                                    # Example:
                                    # 'source_file' (str): the original filename