"""GPT-4o-as-Judge: scores chosen vs rejected pairs with position-bias mitigation."""

import asyncio
import logging
import os
import random
import re

import jsonlines
from openai import AsyncOpenAI, BadRequestError, APIConnectionError, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from tqdm.asyncio import tqdm_asyncio

from config import JUDGE_PROMPT, MODEL_JUDGE, OPENAI_API_KEY

logger = logging.getLogger(__name__)

_total_tokens_used: int = 0
_lock = asyncio.Lock()


async def _track_tokens(usage) -> None:
    global _total_tokens_used
    if usage:
        async with _lock:
            _total_tokens_used += usage.total_tokens


@retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
    wait=wait_exponential(min=2, max=60),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def _judge_call(client: AsyncOpenAI, sem: asyncio.Semaphore, prompt: str) -> str:
    async with sem:
        try:
            response = await client.chat.completions.create(
                model=MODEL_JUDGE,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            await _track_tokens(response.usage)
            return (response.choices[0].message.content or "").strip()
        except BadRequestError as e:
            logger.warning("Judge BadRequestError: %s", e)
            return ""


def _parse_judge_output(text: str) -> tuple[str, str]:
    """Parse judge response. Returns (winner: 'A'|'B'|'', reason)."""
    winner_match = re.search(r"WINNER:\s*([AB])", text, re.IGNORECASE)
    reason_match = re.search(r"REASON:\s*(.+)", text, re.IGNORECASE)
    winner = winner_match.group(1).upper() if winner_match else ""
    reason = reason_match.group(1).strip() if reason_match else text
    return winner, reason


async def judge_pair(entry: dict, client: AsyncOpenAI, sem: asyncio.Semaphore) -> dict:
    """
    Randomly swap A/B, call judge, parse result.
    Return entry with added fields: judge_winner, judge_reason, judge_confirmed (bool).
    """
    # Randomly swap to avoid position bias
    swapped = random.random() < 0.5
    if swapped:
        answer_a = entry["rejected"]
        answer_b = entry["chosen"]
    else:
        answer_a = entry["chosen"]
        answer_b = entry["rejected"]

    prompt = JUDGE_PROMPT.format(
        question=entry["question"],
        answer_a=answer_a,
        answer_b=answer_b,
    )

    raw = await _judge_call(client, sem, prompt)
    winner, reason = _parse_judge_output(raw)

    # Map winner back: if swapped, A=rejected, B=chosen
    if swapped:
        chosen_wins = (winner == "B")
    else:
        chosen_wins = (winner == "A")

    entry["judge_winner"] = winner
    entry["judge_reason"] = reason
    entry["judge_confirmed"] = chosen_wins
    entry["judge_swapped"] = swapped
    return entry


async def run_judging(prompts_path: str, output_path: str, discarded_path: str,
                      concurrency: int = 8) -> None:
    """Stream from prompts.jsonl, judge each pair, write confirmed to output, rest to discarded."""
    global _total_tokens_used
    _total_tokens_used = 0

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    sem = asyncio.Semaphore(concurrency)

    # Resumability
    completed_ids: set[str] = set()
    for path in [output_path, discarded_path]:
        if os.path.exists(path):
            with jsonlines.open(path) as reader:
                for e in reader:
                    completed_ids.add(e["chunk_id"])

    entries: list[dict] = []
    with jsonlines.open(prompts_path) as reader:
        for entry in reader:
            if entry["chunk_id"] not in completed_ids:
                entries.append(entry)

    if not entries:
        logger.info("All entries already judged.")
        return

    logger.info("Judging %d entries...", len(entries))
    confirmed = 0
    discarded = 0

    async def _judge_and_write(entry: dict, w_out, w_disc) -> None:
        nonlocal confirmed, discarded
        result = await judge_pair(entry, client, sem)
        if result["judge_confirmed"]:
            w_out.write(result)
            confirmed += 1
        else:
            w_disc.write(result)
            discarded += 1

    with jsonlines.open(output_path, mode="a") as w_out, \
         jsonlines.open(discarded_path, mode="a") as w_disc:
        tasks = [_judge_and_write(e, w_out, w_disc) for e in entries]
        await tqdm_asyncio.gather(*tasks, desc="Judging pairs")

    total = confirmed + discarded
    rate = confirmed / total * 100 if total else 0
    logger.info("Judging complete. Confirmed: %d, Discarded: %d, Acceptance rate: %.1f%%",
                confirmed, discarded, rate)
    logger.info("Total judge tokens used: %d", _total_tokens_used)
