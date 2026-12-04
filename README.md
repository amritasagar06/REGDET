# REGDET

LLM regression detector. Full README is rewritten on Day 10.

## Dataset

REGDET uses **PolyAI/banking77** (77 banking intents, CC-BY-4.0, attribution: PolyAI).

- Source: https://huggingface.co/datasets/PolyAI/banking77
- Split: original train (10,003) is split 80/20 into train (8,002) and dev (2,001), stratified, seed 42. The original test split (3,080) is untouched and reserved for final evaluation. Never tune against it.
- Regenerate: `python scripts/prepare_banking77.py`
- Provenance, hashes and checks: `data/banking77/data_card.md`

Known data issues (reported, not removed): 3 exact duplicate texts within train, 1 within test, 1 shared train/dev, 5 shared train/test, 2 shared dev/test.

The mock provider is an oracle (it returns gold labels), so mock runs test the pipeline, not model quality.
