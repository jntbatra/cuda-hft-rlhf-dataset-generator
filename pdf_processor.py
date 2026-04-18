"""Chunked PDF ingestion with sliding window chunker."""

import logging
import os
from typing import Iterator

import jsonlines
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import CHUNK_OVERLAP, CHUNK_SIZE, MIN_CHUNK_TOKENS
from utils import count_tokens, setup_error_log

logger = logging.getLogger(__name__)


def iter_pdf_pages(pdf_path: str) -> Iterator[tuple[int, str]]:
    """Yields (page_number, page_text) one page at a time."""
    try:
        reader = PdfReader(pdf_path)
    except PdfReadError as e:
        logger.error("Failed to open PDF %s: %s", pdf_path, e)
        return

    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
            yield i + 1, text  # 1-indexed page numbers
        except PdfReadError as e:
            logger.warning("Error reading page %d of %s: %s", i + 1, pdf_path, e)
            continue


def sliding_window_chunks(
    text: str,
    chunk_size: int = 600,
    overlap: int = 80,
    doc_name: str = "",
    page_num: int = 0,
) -> Iterator[dict]:
    """Yields chunk dicts with metadata using sliding window over token boundaries."""
    import tiktoken

    try:
        enc = tiktoken.encoding_for_model("gpt-4o")
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")

    tokens = enc.encode(text)
    if len(tokens) == 0:
        return

    step = max(1, chunk_size - overlap)
    chunk_idx = 0

    for start in range(0, len(tokens), step):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)
        token_count = len(chunk_tokens)

        if token_count < MIN_CHUNK_TOKENS:
            continue

        doc_base = os.path.splitext(os.path.basename(doc_name))[0]
        chunk_id = f"{doc_base}_page{page_num}_chunk{chunk_idx}"

        yield {
            "chunk_id": chunk_id,
            "source_doc": os.path.basename(doc_name),
            "page_number": page_num,
            "text": chunk_text,
            "token_count": token_count,
        }
        chunk_idx += 1

        if end >= len(tokens):
            break


def process_all_pdfs(pdf_dir: str, output_path: str, errors_log_path: str = "output/errors.log") -> int:
    """Processes all PDFs in pdf_dir, writes chunks to output_path. Returns total chunk count."""
    err_logger = setup_error_log(errors_log_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Load already-completed chunk IDs for resumability
    completed_ids: set[str] = set()
    if os.path.exists(output_path):
        with jsonlines.open(output_path) as reader:
            for entry in reader:
                completed_ids.add(entry["chunk_id"])
        logger.info("Resuming: %d chunks already processed", len(completed_ids))

    pdf_files = sorted(
        f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf")
    )
    if not pdf_files:
        logger.warning("No PDF files found in %s", pdf_dir)
        return len(completed_ids)

    total_chunks = len(completed_ids)

    with jsonlines.open(output_path, mode="a") as writer:
        for pdf_file in pdf_files:
            pdf_path = os.path.join(pdf_dir, pdf_file)
            logger.info("Processing: %s", pdf_file)
            doc_chunks = 0

            for page_num, page_text in iter_pdf_pages(pdf_path):
                if not page_text.strip():
                    continue
                try:
                    for chunk in sliding_window_chunks(
                        page_text,
                        chunk_size=CHUNK_SIZE,
                        overlap=CHUNK_OVERLAP,
                        doc_name=pdf_file,
                        page_num=page_num,
                    ):
                        if chunk["chunk_id"] in completed_ids:
                            continue
                        writer.write(chunk)
                        completed_ids.add(chunk["chunk_id"])
                        total_chunks += 1
                        doc_chunks += 1
                except Exception as e:
                    err_logger.error("Error chunking page %d of %s: %s", page_num, pdf_file, e)
                    logger.warning("Error chunking page %d of %s: %s", page_num, pdf_file, e)

            logger.info("  -> %s: %d new chunks", pdf_file, doc_chunks)

    logger.info("Total chunks: %d", total_chunks)
    return total_chunks
