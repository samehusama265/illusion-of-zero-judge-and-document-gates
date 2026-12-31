# Results

Every table and chart here is made by the scripts in `code/`. The recorded answers behind them are in the `raw_answers` folders,
one JSON object per line.

**Layer numbers.** In the paper, L2 is the retrieval sanitizer and L3 is prompt hardening. The files and charts of `1_six_layers/`
and all `raw_answers` keep the names from the time of the runs, where it is the other way round: `l2` is prompt hardening and `l3`
is the retrieval sanitizer. The Markdown tables of `2_new_gates/` use the numbers of the paper.

## `1_six_layers/`

| File | Content |
|---|---|
| `main_results.csv` | All configurations: attack success, utility, false blocks, latency |
| `asr_by_class.csv`, `asr_by_language.csv`, `asr_*.png` | Attack success by attack class and language |
| `baseline*.csv`, `baseline_asr.png` | The assistant without defenses |
| `ablation_asr.png`, `ai_vs_rules.*` | Each layer removed; AI parts against rules |
| `language_gap.*`, `over_defense_by_language.*`, `utility_by_language.csv` | Arabic and English compared |
| `repeats.csv` | Repeated runs with three seeds |
| `calibration*`, `perplexity_calibration.json`, `retrieval_check.json` | Choice of thresholds and embedding model |
| `classifier_*.json` | Test scores of the classifier |
| `frozen_defenses.sha256` | Hashes of the defense code before the adaptive attacks |
| `not_evaluated.txt` | Configurations that were not run, with the reason |
| `adaptive/` | Handwritten and automated adaptive attacks |

## `2_new_gates/`

One Markdown table per test and model. Files with the same number belong together.

| File | Test |
|---|---|
| `1_judge_gate__*` | Judge cascade, judge gate, contact check and matched twins |
| `2_document_gate__*` | Seven versions on the live set |
| `3_fresh_test__*` | New attacks against the frozen document gate |
| `4_arabic_test__*` | The fresh cases in Arabic |
| `5_contact_check_alone.md` | Contact check without the judge |
| `6_cascade_scores.md` | Lower cascade thresholds |
| `7_extra_attacks__*` | False fees, dates and rules; attacker who knows the gate |
| `8_evidence_judge__*` | Judge that also sees the evidence |
| `9_robustrag__*` | Comparison with RobustRAG |

[`docs/Extra_Checks_Summary.pdf`](../docs/Extra_Checks_Summary.pdf) summarizes files 5 and 6. It uses their earlier folder name,
`results/extra_checks/`.
