"""Final JSONL serialization in HuggingFace TRL DPO format with category classification."""

import asyncio
import logging
import os

import jsonlines
from openai import AsyncOpenAI, BadRequestError, APIConnectionError, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from tqdm.asyncio import tqdm_asyncio

from config import (
    CATEGORIES,
    CATEGORIZE_PROMPT,
    MODEL_CATEGORIZE,
    OPENAI_API_KEY,
    SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)


@retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
    wait=wait_exponential(min=2, max=60),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def _categorize(client: AsyncOpenAI, sem: asyncio.Semaphore, question: str) -> str:
    """Classify a question into one of the predefined categories."""
    async with sem:
        try:
            prompt = CATEGORIZE_PROMPT.format(
                question=question, categories=", ".join(CATEGORIES)
            )
            response = await client.chat.completions.create(
                model=MODEL_CATEGORIZE,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            cat = (response.choices[0].message.content or "").strip().lower()
            return cat if cat in CATEGORIES else "other"
        except BadRequestError:
            return "other"


def _format_dpo_entry(entry: dict, category: str) -> dict:
    """Format entry into HuggingFace TRL DPO format."""
    return {
        "prompt": f"You are an expert CUDA/HFT engineer.\n\nQuestion: {entry['question']}",
        "chosen": entry["chosen"],
        "rejected": entry["rejected"],
        "metadata": {
            "source_doc": entry["source_doc"],
            "page_number": entry["page_number"],
            "chunk_id": entry["chunk_id"],
            "judge_reason": entry.get("judge_reason", ""),
            "category": category,
        },
    }


async def run_finalize(judged_path: str, output_path: str, concurrency: int = 8) -> None:
    """Read judged entries, categorize, format as DPO, write to final output."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    sem = asyncio.Semaphore(concurrency)

    entries: list[dict] = []
    with jsonlines.open(judged_path) as reader:
        for entry in reader:
            entries.append(entry)

    if not entries:
        logger.info("No judged entries to finalize.")
        return

    logger.info("Categorizing %d entries...", len(entries))

    # Categorize all entries
    categories = await tqdm_asyncio.gather(
        *[_categorize(client, sem, e["question"]) for e in entries],
        desc="Categorizing",
    )

    # Write DPO-formatted output
    # Write to temp path, then dedup into final
    temp_path = output_path + ".tmp"
    with jsonlines.open(temp_path, mode="w") as writer:
        for entry, cat in zip(entries, categories):
            writer.write(_format_dpo_entry(entry, cat))

    # Dedup
    from utils import deduplicate_jsonl
    kept = deduplicate_jsonl(temp_path, output_path, threshold=0.85)
    os.remove(temp_path)

    logger.info("Finalization complete. %d entries written to %s", kept, output_path)
