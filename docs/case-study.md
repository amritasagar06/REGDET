# Case study: can a better prompt fix the LLM's weakest intents?

Status: **expectations written before any variant was run (2026-12-18). Results are added after the
runs and the expectations below are not edited.**

## Change

The approved prompt (`prompts/banking77_classifier.txt`, version `788bfd5e`) scores macro-F1 0.8128
on the 385-example dev subset (accuracy 0.8052, 4.4% invalid output) with `openai/gpt-oss-20b`,
below the TF-IDF baseline (0.8385). Its most frequent errors on dev were:

| True intent | Predicted | Count |
|---|---|---|
| get_physical_card | change_pin | 4 |
| top_up_by_bank_transfer_charge | transfer_fee_charged | 3 |
| beneficiary_not_allowed | failed_transfer | 3 |
| card_arrival | card_delivery_estimate | 2 |
| top_up_reverted | top_up_failed | 2 |

Intent names alone mislead the model: in the training data `get_physical_card` means asking about
the card **PIN**, not about the card. Three variants test whether more context helps
(`prompts/experiments/`): `short` (shorter instructions), `descriptions` (hints for 13 confusable
intents) and `fewshot` (13 training examples). The exact change for `descriptions`:

```diff
--- prompts/banking77_classifier.txt
+++ prompts/experiments/descriptions.txt
@@ -7,0 +8,15 @@
+Hints for labels that are easy to confuse (taken from the labelled training data):
+- get_physical_card: questions about the card PIN (where it is, when it arrives, a PIN that has not arrived). Not about the card itself.
+- change_pin: wanting to change or reset an existing PIN.
+- order_physical_card: asking how to order, pay for or get a physical card.
+- card_arrival: a card that has not arrived yet, or tracking it.
+- card_delivery_estimate: how long card delivery takes or when it can arrive.
+- top_up_by_bank_transfer_charge: fees when topping up by bank transfer.
+- transfer_fee_charged: an unexpected fee charged on a transfer already made.
+- beneficiary_not_allowed: a beneficiary or payee being refused or blocked.
+- failed_transfer: a transfer that did not complete.
+- top_up_failed: a top-up that did not go through.
+- top_up_reverted: a top-up that appeared and then was reversed or cancelled.
+- pending_transfer: a transfer that is still pending.
+- transfer_timing: how long a transfer takes to arrive.
+
```

## Expectation (written before running)

- `descriptions`: macro-F1 improves by about 0.01 to 0.04 versus the approved prompt, with the gain
  concentrated in `get_physical_card` and the transfer-fee intents. With 385 examples the 95%
  interval is about ±0.05 wide, so I expect the verdict to be PASS but the improvement not to be
  statistically significant.
- `fewshot`: a similar or slightly larger gain on the same intents, at roughly 50% more prompt tokens.
- `short`: macro-F1 within ±0.02 of the approved prompt, with fewer prompt tokens. I do not expect
  fewer invalid outputs.
- No variant is expected to introduce a FAILED verdict.

## Result

Run each variant (`python -m regdet.gate record ...` then `check ... --out reports/experiments`,
see the README), then paste the output of `python scripts/summarize_experiments.py` here.

_To be filled in from `reports/experiments/experiment_*.json`: delta, CI, verdict, invalid rate and
tokens per variant, and the per-intent table._

## Per intent

_Before and after for the intents above. Each intent has 5 examples, so these are leads, not conclusions._

## Decision

_Adopt or reject each variant, and why. Adopting a prompt means a new recording, `gate approve` and a
pull request; the held-out LLM test result then describes the old prompt, and the README must say so._

## Limits

- `descriptions` was written after looking at dev errors, so its result is **dev-tuned** and
  optimistic; `fewshot` examples come from the training split only.
- One model, one 385-example subset, one run per variant. Run-to-run noise (about 1.1 points of
  accuracy between identical runs) is comparable to the effects being measured.
- Per-intent changes rest on 5 examples each.
