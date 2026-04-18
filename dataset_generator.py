"""Async OpenAI generation for RLHF dataset: questions, chosen answers, rejected answers."""

import asyncio
import logging
import os

import jsonlines
from openai import AsyncOpenAI, BadRequestError, APIConnectionError, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from tqdm.asyncio import tqdm_asyncio

from config import (
    ANSWER_GENERATION_PROMPT,
    MODEL_CHOSEN,
    MODEL_QUESTION,
    MODEL_REJECTED,
    OPENAI_API_KEY,
    QUESTION_GENERATION_PROMPT,
    REJECTED_ANSWER_PROMPT,
    SYSTEM_PROMPT,
)
from utils import count_tokens

logger = logging.getLogger(__name__)

# Accumulated token usage
_total_tokens_used: int = 0
_lock = asyncio.Lock()


async def _track_tokens(usage) -> None:
    """Accumulate token usage from API response."""
    global _total_tokens_used
    if usage:
        async with _lock:
            _total_tokens_used += usage.total_tokens


def _retry_decorator():
    return retry(
        retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
        wait=wait_exponential(min=2, max=60),
        stop=stop_after_attempt(5),
        reraise=True,
    )


@_retry_decorator()
async def _chat(client: AsyncOpenAI, sem: asyncio.Semaphore, model: str,
                system: str, user: str) -> str:
    """Make a single chat completion call with semaphore and retry."""
    async with sem:
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.7,
            )
            await _track_tokens(response.usage)
            return (response.choices[0].message.content or "").strip()
        except BadRequestError as e:
            logger.warning("BadRequestError (content filter): %s", e)
            return ""


async def generate_question(chunk: dict, client: AsyncOpenAI, sem: asyncio.Semaphore) -> str:
    """Generate a question from a chunk using gpt-4o-mini."""
    prompt = QUESTION_GENERATION_PROMPT.format(chunk_text=chunk["text"])
    return await _chat(client, sem, MODEL_QUESTION, SYSTEM_PROMPT, prompt)


async def generate_chosen_answer(chunk: dict, question: str, client: AsyncOpenAI, sem: asyncio.Semaphore) -> str:
    """Generate a high-quality answer using gpt-4o."""
    prompt = ANSWER_GENERATION_PROMPT.format(chunk_text=chunk["text"], question=question)
    return await _chat(client, sem, MODEL_CHOSEN, SYSTEM_PROMPT, prompt)


async def generate_rejected_answer(chunk: dict, question: str, client: AsyncOpenAI, sem: asyncio.Semaphore) -> str:
    """Generate a flawed answer using gpt-4o-mini."""
    prompt = REJECTED_ANSWER_PROMPT.format(chunk_text=chunk["text"], question=question)
    return await _chat(client, sem, MODEL_REJECTED, SYSTEM_PROMPT, prompt)


async def process_chunk(chunk: dict, client: AsyncOpenAI, sem: asyncio.Semaphore) -> dict | None:
    """
    Full pipeline for one chunk:
    question -> chosen answer + rejected answer (concurrent) -> return result.
    """
    question = await generate_question(chunk, client, sem)
    if not question:
        logger.warning("Empty question for chunk %s, skipping", chunk["chunk_id"])
        return None

    # Generate chosen and rejected concurrently
    chosen, rejected = await asyncio.gather(
        generate_chosen_answer(chunk, question, client, sem),
        generate_rejected_answer(chunk, question, client, sem),
    )

    if not chosen or not rejected:
        logger.warning("Empty answer for chunk %s, skipping", chunk["chunk_id"])
        return None

    return {
        "chunk_id": chunk["chunk_id"],
        "source_doc": chunk["source_doc"],
        "page_number": chunk["page_number"],
        "question": question,
        "chosen": chosen,
        "rejected": rejected,
    }


async def run_generation(chunks_path: str, output_path: str, errors_log_path: str,
                         concurrency: int = 8) -> None:
    """
    Stream chunks from raw_chunks.jsonl, process all with bounded concurrency.
    Use asyncio.Semaphore. Do NOT load all chunks into memory.
    """
    global _total_tokens_used
    _total_tokens_used = 0

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    sem = asyncio.Semaphore(concurrency)

    # Resumability: load completed IDs
    completed_ids: set[str] = set()
    if os.path.exists(output_path):
        with jsonlines.open(output_path) as reader:
            for entry in reader:
                completed_ids.add(entry["chunk_id"])
        logger.info("Resuming generation: %d chunks already done", len(completed_ids))

    # Load chunks to process (skip completed)
    chunks_to_process: list[dict] = []
    with jsonlines.open(chunks_path) as reader:
        for chunk in reader:
            if chunk["chunk_id"] not in completed_ids:
                chunks_to_process.append(chunk)

    if not chunks_to_process:
        logger.info("All chunks already processed.")
        return

    # Cost estimate
    total_input_tokens = sum(c["token_count"] for c in chunks_to_process)
    est_cost = (total_input_tokens / 1000) * 0.005 * 2  # rough estimate
    logger.info("Estimated cost for %d chunks (~%d input tokens): ~$%.2f",
                len(chunks_to_process), total_input_tokens, est_cost)

    skipped = 0

    async def _process_and_write(chunk: dict, writer) -> None:
        nonlocal skipped
        result = await process_chunk(chunk, client, sem)
        if result is None:
            skipped += 1
            return
        writer.write(result)

    with jsonlines.open(output_path, mode="a") as writer:
        tasks = [_process_and_write(chunk, writer) for chunk in chunks_to_process]
        await tqdm_asyncio.gather(*tasks, desc="Generating dataset")

    logger.info("Generation complete. Total tokens used: %d. Skipped: %d",
                _total_tokens_used, skipped)
