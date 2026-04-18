"""Configuration constants and prompt templates for CUDA HFT RLHF dataset generation."""

import os
from dotenv import load_dotenv

load_dotenv()

# --- Environment ---
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
CONCURRENCY: int = int(os.getenv("CONCURRENCY", "8"))
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "80"))
PDF_DIR: str = os.getenv("PDF_DIR", "./pdfs")
OUTPUT_DIR: str = os.getenv("OUTPUT_DIR", "./output")
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

# --- File paths ---
RAW_CHUNKS_PATH: str = os.path.join(OUTPUT_DIR, "raw_chunks.jsonl")
PROMPTS_PATH: str = os.path.join(OUTPUT_DIR, "prompts.jsonl")
RLHF_DATASET_PATH: str = os.path.join(OUTPUT_DIR, "rlhf_dataset.jsonl")
DISCARDED_PATH: str = os.path.join(OUTPUT_DIR, "discarded.jsonl")
ERRORS_LOG_PATH: str = os.path.join(OUTPUT_DIR, "errors.log")

# --- Model routing ---
# Model routing strategy:
# - Question generation:  gpt-4o-mini  (~$0.00015/1K tokens)
# - Chosen answer:        gpt-4o       (~$0.005/1K tokens)  <- quality matters here
# - Rejected answer:      gpt-4o-mini  (~$0.00015/1K tokens)
# - Judge scoring:        gpt-4o       (~$0.005/1K tokens)
# Estimated cost for 1000 chunks: ~$8-12 total
MODEL_QUESTION: str = "gpt-4o-mini"
MODEL_CHOSEN: str = "gpt-4o"
MODEL_REJECTED: str = "gpt-4o-mini"
MODEL_JUDGE: str = "gpt-4o"
MODEL_CATEGORIZE: str = "gpt-4o-mini"

# --- Token limits ---
MIN_CHUNK_TOKENS: int = 100

# --- Categories ---
CATEGORIES: list[str] = [
    "kernel_optimization",
    "memory_bandwidth",
    "latency_pipeline",
    "order_book_gpu",
    "numerical_precision",
    "lock_free_algorithms",
    "pcie_nvlink",
    "other",
]

# --- Prompt templates ---
SYSTEM_PROMPT: str = """
You are an expert in CUDA programming and High-Frequency Trading (HFT) systems.
Given a technical passage from a research paper on CUDA-accelerated HFT algorithms,
generate a realistic question that a CUDA/HFT engineer would ask.
The question should target one of these categories:
- Kernel optimization (memory coalescing, warp divergence, occupancy)
- Latency-critical data structures (order books, ring buffers on GPU)
- CUDA streams and pipeline overlap for tick data processing
- PCIe/NVLink bandwidth optimization for market data ingestion
- Numerical precision tradeoffs (FP16/FP32/FP64) in pricing kernels
- Lock-free GPU algorithms for concurrent order matching
"""

QUESTION_GENERATION_PROMPT: str = """
Passage from research paper:
\"\"\"
{chunk_text}
\"\"\"

Generate ONE specific, technical question that this passage helps answer.
The question must be answerable using only the information in this passage.
Output only the question, no preamble.
"""

ANSWER_GENERATION_PROMPT: str = """
Context from research paper:
\"\"\"
{chunk_text}
\"\"\"

Question: {question}

Write a detailed, technically accurate answer. Use specific CUDA API names,
kernel optimization techniques, and HFT-specific considerations where relevant.
Assume the reader is a senior CUDA engineer working on sub-microsecond trading systems.
"""

REJECTED_ANSWER_PROMPT: str = """
Context from research paper:
\"\"\"
{chunk_text}
\"\"\"

Question: {question}

Write a plausible but subtly flawed answer to this question. The answer should:
- Sound technically credible on the surface
- Contain 1-2 specific errors: wrong API usage, missed optimization opportunity,
  incorrect latency assumption, or suboptimal memory access pattern
- NOT be obviously wrong — it should be the kind of mistake a junior CUDA engineer makes
Output only the answer.
"""

JUDGE_PROMPT: str = """
You are evaluating two answers to a CUDA/HFT question for correctness, depth, and practical accuracy.

Question: {question}

Answer A:
{answer_a}

Answer B:
{answer_b}

Which answer is better? Respond with ONLY "A" or "B" and a one-line reason.
Format: WINNER: A|B
REASON: <one line>
"""

CATEGORIZE_PROMPT: str = """
Classify the following question into exactly one category.

Question: {question}

Categories: {categories}

Respond with ONLY the category name, nothing else.
"""
