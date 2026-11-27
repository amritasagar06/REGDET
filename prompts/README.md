# Prompts

Each YAML file in this folder is **one version of the prompt** that REGDET evaluates. In CI, every pull request that
changes a `*.yaml` file here is run against the approved baseline (`baselines/baseline.json`) and can be blocked.

## Files you will typically find here
| File | Purpose |
|---|---|
| `v1.yaml` | The baseline prompt: the approved reference that other prompts are compared against |
| `v2_bad.yaml` | A deliberately bad prompt ("always choose general unless the email contains the word refund") used to prove the gate catches regressions |
| `v3_bad.yaml` | A copy of the bad prompt used for the demo pull request that was blocked (exists only on its demo branch unless merged) |
| `v3_good.yaml` | A copy of the baseline prompt used for the demo pull request that passed (exists only on its demo branch unless merged) |

## Format
| Field | Meaning |
|---|---|
| `version` | Short unique label, shown in reports and Slack |
| `timestamp` | When the prompt was written (ISO 8601 text) |
| `model` | Model name sent to the provider (for example `openai/gpt-oss-20b` on Groq) |
| `temperature` | Randomness; `0.0` is least random but not guaranteed identical between runs |
| `system_prompt` | The instructions: category rules and the JSON output format |
| `few_shot` | Worked examples shown to the model before the real email |
| `mock_noise` | **Test-only** setting used by the fake mock provider to simulate a worse prompt; ignored by real models (planned to move out of this file) |

## Adding a prompt
1. Copy `v1.yaml`, change `version`, and edit `system_prompt` or `few_shot`.
2. Open a pull request. CI evaluates only the `*.yaml` files that changed.
3. Read the PR comment: PASS, WARNING, CRITICAL (blocked) or INCONCLUSIVE (the model could not be measured, so nothing is claimed).

## Conventions (planned)
- Name files by purpose: `v<number>_<purpose>.yaml`.
- Few-shot examples should come from the training split once real-data splits exist, never from test cases.
