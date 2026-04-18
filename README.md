# CUDA HFT RLHF Dataset Generator

Generates RLHF preference datasets (chosen/rejected pairs) from CUDA HFT research papers for DPO fine-tuning.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

## Usage

Place PDF files in `pdfs/`, then run:

```bash
# Full pipeline
python main.py --step all

# Individual steps
python main.py --step chunk       # PDF chunking only
python main.py --step generate    # Dataset generation (needs chunks)
python main.py --step judge       # Judge scoring (needs prompts)
python main.py --step finalize    # Dedup + categorize + stats
python main.py --step stats       # Print stats only

# Custom concurrency
python main.py --step all --concurrency 4
```

## Pipeline

1. **Chunk** - Extract text from PDFs page-by-page, sliding window chunker (600 tokens, 80 overlap)
2. **Generate** - For each chunk: generate question (gpt-4o-mini), chosen answer (gpt-4o), rejected answer (gpt-4o-mini)
3. **Judge** - GPT-4o judges each pair with position-bias mitigation (random swap)
4. **Finalize** - Categorize, deduplicate (MinHash LSH), output HuggingFace TRL DPO format

## Output

Final dataset: `output/rlhf_dataset.jsonl` in DPO format:

```json
{
  "prompt": "You are an expert CUDA/HFT engineer.\n\nQuestion: ...",
  "chosen": "...",
  "rejected": "...",
  "metadata": {"source_doc": "...", "category": "...", ...}
}
```

## Resumability

All steps are resumable. If interrupted, re-run the same command and it picks up where it left off.
