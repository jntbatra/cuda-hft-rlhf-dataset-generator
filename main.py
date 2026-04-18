"""Entry point for the CUDA HFT RLHF Dataset Generator pipeline."""

import argparse
import asyncio
import os
import sys

from dotenv import load_dotenv

load_dotenv()

from config import (
    CONCURRENCY,
    DISCARDED_PATH,
    ERRORS_LOG_PATH,
    OUTPUT_DIR,
    PDF_DIR,
    PROMPTS_PATH,
    RAW_CHUNKS_PATH,
    RLHF_DATASET_PATH,
)
from utils import print_dataset_stats, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CUDA HFT RLHF Dataset Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Steps:
  all       - Run full pipeline
  chunk     - Only PDF chunking
  generate  - Only dataset generation (needs chunks)
  judge     - Only judging pass (needs prompts)
  finalize  - Only dedup + categorize + stats (needs judged output)
  stats     - Print dataset stats only
        """,
    )
    parser.add_argument(
        "--step",
        choices=["all", "chunk", "generate", "judge", "finalize", "stats"],
        default="all",
        help="Which pipeline step to run (default: all)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=CONCURRENCY,
        help=f"Max concurrent API requests (default: {CONCURRENCY})",
    )
    return parser.parse_args()


def run_chunk() -> int:
    from pdf_processor import process_all_pdfs

    print(f"\n[CHUNK] Processing PDFs from {PDF_DIR}...")
    count = process_all_pdfs(PDF_DIR, RAW_CHUNKS_PATH, ERRORS_LOG_PATH)
    print(f"[CHUNK] Done. Total chunks: {count}")
    return count


def run_generate(concurrency: int) -> None:
    from dataset_generator import run_generation

    if not os.path.exists(RAW_CHUNKS_PATH):
        print("[ERROR] raw_chunks.jsonl not found. Run --step chunk first.")
        sys.exit(1)
    print(f"\n[GENERATE] Generating dataset from {RAW_CHUNKS_PATH}...")
    asyncio.run(run_generation(RAW_CHUNKS_PATH, PROMPTS_PATH, ERRORS_LOG_PATH, concurrency))
    print("[GENERATE] Done.")


def run_judge(concurrency: int) -> None:
    from judge import run_judging

    if not os.path.exists(PROMPTS_PATH):
        print("[ERROR] prompts.jsonl not found. Run --step generate first.")
        sys.exit(1)
    print(f"\n[JUDGE] Judging pairs from {PROMPTS_PATH}...")
    # Judged output goes to a separate file, then finalize writes final dataset
    judged_path = os.path.join(OUTPUT_DIR, "judged.jsonl")
    asyncio.run(run_judging(PROMPTS_PATH, judged_path, DISCARDED_PATH, concurrency))
    print("[JUDGE] Done.")


def run_finalize(concurrency: int) -> None:
    from output_writer import run_finalize

    judged_path = os.path.join(OUTPUT_DIR, "judged.jsonl")
    if not os.path.exists(judged_path):
        print("[ERROR] judged.jsonl not found. Run --step judge first.")
        sys.exit(1)
    print(f"\n[FINALIZE] Categorizing and deduplicating...")
    asyncio.run(run_finalize(judged_path, RLHF_DATASET_PATH, concurrency))
    print("[FINALIZE] Done.")
    print_dataset_stats(RLHF_DATASET_PATH)


def run_stats() -> None:
    if not os.path.exists(RLHF_DATASET_PATH):
        print("[ERROR] rlhf_dataset.jsonl not found. Run full pipeline first.")
        sys.exit(1)
    print_dataset_stats(RLHF_DATASET_PATH)


def main() -> None:
    args = parse_args()
    setup_logging()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Validate API key for steps that need it
    if args.step in ("all", "generate", "judge", "finalize"):
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key or api_key == "sk-...":
            print("[ERROR] OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
            sys.exit(1)

    if args.step == "all":
        run_chunk()
        run_generate(args.concurrency)
        run_judge(args.concurrency)
        run_finalize(args.concurrency)
    elif args.step == "chunk":
        run_chunk()
    elif args.step == "generate":
        run_generate(args.concurrency)
    elif args.step == "judge":
        run_judge(args.concurrency)
    elif args.step == "finalize":
        run_finalize(args.concurrency)
    elif args.step == "stats":
        run_stats()


if __name__ == "__main__":
    main()
