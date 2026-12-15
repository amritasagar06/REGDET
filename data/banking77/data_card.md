# BANKING77 data card

- **Dataset:** PolyAI/banking77
- **Source:** https://huggingface.co/datasets/PolyAI/banking77
- **Revision:** 1846984189f2bc0ac51c6fc3a600fa9e1714e0c6
- **Licence:** CC-BY-4.0 (attribution required: PolyAI, BANKING77)
- **Retrieval date:** 2026-12-15
- **Intents:** 77 (loaded dynamically from dataset metadata; see labels.json)
- **Original split sizes:** train=10003, test=3080
- **Split seed:** 42 (stratified by label)
- **Dev fraction of original train:** 0.2

## Splits used by REGDET

| Split | Rows | Min / max rows per class |
|---|---|---|
| train | 8002 | 28 / 149 |
| dev | 2001 | 7 / 38 |
| test | 3080 | 40 / 40 |

- `train` + `dev` = original train split (stratified, seeded).
- `test` = original test split, unchanged. Do not tune prompts or models against it.
- Row ids come from the index in the ORIGINAL split (`train-NNNNN`, `test-NNNNN`); dev rows keep their original train ids.

## Duplicate / leakage checks (text lower-cased, whitespace-normalised)

- exact duplicates within train: 3
- exact duplicates within dev: 0
- exact duplicates within test: 1
- texts shared train dev: 1
- texts shared train test: 5
- texts shared dev test: 2

## File hashes (SHA-256)

- `train.jsonl`: `62c20afea267c56604abf2de8b55dc9c1a7574a8d1688341fe91119cf2a3430d`
- `dev.jsonl`: `05dcd0eefbbe36a3d83ba1db9e0065b4138844179b6ed2af0c40a60c00239817`
- `test.jsonl`: `c2a845e9092718527a0c8e5d86f4a25816cd954072df344754a48483f833c649`
- `labels.json`: `533aeccde1ffc2c6db1e935ee3d7bd4cf5edf8aa95e7e9f2909e1290c5f49ecc`

Regenerate with: `python scripts/prepare_banking77.py --seed 42 --dev-size 0.2`
