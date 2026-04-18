"""Utility functions: token counting, deduplication, logging, stats."""

import logging
import os
from collections import Counter
from typing import Iterator

import jsonlines
import tiktoken

logger = logging.getLogger(__name__)


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Use tiktoken to count tokens accurately."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def deduplicate_jsonl(input_path: str, output_path: str, threshold: float = 0.85) -> int:
    """
    MinHash LSH deduplication on the 'prompt' field.
    Remove near-duplicate prompts (Jaccard similarity > threshold).
    Uses datasketch.MinHashLSH.
    Returns number of unique entries kept.
    """
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    entries: list[dict] = []
    kept_indices: list[int] = []

    with jsonlines.open(input_path) as reader:
        for entry in reader:
            entries.append(entry)

    for i, entry in enumerate(entries):
        mh = MinHash(num_perm=128)
        words = entry.get("prompt", "").lower().split()
        for word in words:
            mh.update(word.encode("utf-8"))
        try:
            lsh.insert(f"entry_{i}", mh)
            kept_indices.append(i)
        except ValueError:
            # Duplicate detected by LSH
            logger.debug("Dedup: dropping entry %d (near-duplicate)", i)

    with jsonlines.open(output_path, mode="w") as writer:
        for i in kept_indices:
            writer.write(entries[i])

    removed = len(entries) - len(kept_indices)
    logger.info("Deduplication: %d entries -> %d kept (%d removed)", len(entries), len(kept_indices), removed)
    return len(kept_indices)


def print_dataset_stats(jsonl_path: str) -> None:
    """Print a summary table of the final dataset."""
    if not os.path.exists(jsonl_path):
        print(f"Dataset file not found: {jsonl_path}")
        return

    entries: list[dict] = []
    with jsonlines.open(jsonl_path) as reader:
        for entry in reader:
            entries.append(entry)

    total = len(entries)
    if total == 0:
        print("Dataset is empty.")
        return

    # Category counts
    cat_counter: Counter = Counter()
    doc_counter: Counter = Counter()
    prompt_token_lengths: list[int] = []

    for entry in entries:
        meta = entry.get("metadata", {})
        cat_counter[meta.get("category", "unknown")] += 1
        doc_counter[meta.get("source_doc", "unknown")] += 1
        prompt_token_lengths.append(count_tokens(entry.get("prompt", "")))

    avg_prompt_tokens = sum(prompt_token_lengths) / len(prompt_token_lengths) if prompt_token_lengths else 0

    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    print(f"Total examples: {total}")
    print(f"Average prompt token length: {avg_prompt_tokens:.1f}")
    print()
    print("Examples per category:")
    for cat, count in cat_counter.most_common():
        print(f"  {cat}: {count} ({count/total*100:.1f}%)")
    print()
    print("Examples per source document:")
    for doc, count in doc_counter.most_common():
        pct = count / total * 100
        flag = " ⚠️ >30%" if pct > 30 else ""
        print(f"  {doc}: {count} ({pct:.1f}%){flag}")
    print("=" * 60 + "\n")


def chunk_list(lst: list, n: int) -> Iterator[list]:
    """Yield successive n-sized chunks from list. Used for batch API calls."""
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def setup_logging(level: str = "INFO") -> None:
    """Configure logging for the pipeline."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def setup_error_log(error_log_path: str) -> logging.Logger:
    """Set up a dedicated file logger for errors."""
    err_logger = logging.getLogger("error_file")
    err_logger.setLevel(logging.WARNING)
    os.makedirs(os.path.dirname(error_log_path), exist_ok=True)
    handler = logging.FileHandler(error_log_path, mode="a")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    err_logger.addHandler(handler)
    return err_logger
