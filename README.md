<div align="center">

# The Illusion of Zero

### Action-Aware Judge and Document Gates Against Prompt Injection in Arabic RAG Systems

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/LLMs-Ollama%20(local)-000000.svg)](https://ollama.com/)

**Yasmine Zein<sup>1</sup> · Farida Essam<sup>1</sup> · Martina Maher<sup>1</sup> · Nada Essam<sup>1</sup> · Ahmed Khaled<sup>1</sup> · Sameh Usama<sup>1</sup> · Ahmed Arafa<sup>1,2</sup>**

<sup>1</sup> Faculty of Computer Science and Information Technology, Egypt-Japan University of Science and Technology (E-JUST), Alexandria, Egypt
<br><sup>2</sup> Department of Computer Science and Engineering, Faculty of Electronic Engineering, Menoufia University, Menouf, Egypt

[Overview](#overview) · [Structure](#repository-structure) · [Pipeline](#pipeline) · [Results](#results) · [Installation](#installation) · [Reproducing the paper](#reproducing-the-paper) · [Citation](#citation)

</div>

---

## Overview

A layered defense that reports a **0% attack success rate** looks secure, but the number does not show whether its
strongest check, an LLM judge, ever ran. We study this in the **Quillfeather Assistant** (named QuillBot in the code), a
university helpdesk assistant with retrieval, two simulated tools and six defense layers. We attack it in English and in
four Arabic-family forms: Modern Standard Arabic (MSA), Egyptian Arabic, Arabizi and mixed text.

We first show what a zero hides, the *illusion of zero*: six layers lower the attack success rate from 20.0% to 0% on 1,243
attacks, yet on 125 documents with a planted false fact the judge of a cascade never ran, on any of three answering models.

**Contributions**

- **A judge gate.** It calls the judge when an answer uses a tool or repeats a contact from a document. Matched twins show how
  often the judge blocks for the wrong reason.
- **A contact check.** It compares the contacts in an answer with an official list, without a model.
- **A document gate.** Before the model reads a passage, it compares e-mail addresses, links, phone numbers, codes and
  places with verified information and cuts the sentences it cannot verify. It needs no additional model call. It is a
  targeted check, not a fact checker: false fees, dates and rules pass.
- **Three answering models of two kinds.** Both gates are tested on the transformers Llama 3.1 8B and Qwen 2.5 7B and on the
  state-space model Falcon3-Mamba 7B. A fine-tuned XLM-RoBERTa is the injection classifier.
- **An Arabic evaluation** of attacks, guards, normal questions and both gates.

## Repository structure

```
├── code/                  everything that runs (work from this folder)
│   ├── app/               the assistant: LLM client, retrieval, tools, prompts, chat page
│   ├── attacks/           attack classes, generator, adaptive attacks, live cases of the gates
│   ├── defenses/          layers L1 to L6, classifier, contact check, document gate
│   ├── eval/              harness, scoring, metrics, charts
│   ├── scripts/           experiments of the paper, training, checks
│   ├── data/              documents, questions, synthetic records, gate data
│   ├── tests/             unit and integration tests
│   ├── config.yaml        all settings
│   └── demo.py            demo with a switch for each gate
├── results/
│   ├── 1_six_layers/      static suite, ablations, languages, adaptive attacks
│   └── 2_new_gates/       judge gate, document gate, fresh, Arabic and extra tests
├── docs/                  threat model, detailed results, figures
└── START_DEMO.bat         starts the demo on Windows
```

[`results/README.md`](results/README.md) says which file holds which experiment. The tag
[`paper-v1`](../../tree/paper-v1) keeps the first version of the code and results, in the earlier folder layout.

## Pipeline

<p align="center">
  <img src="docs/figures/overview.png" width="900" alt="Complete system, from the question to the answer">
</p>
<p align="center"><em>Solid blue boxes are the six defense layers, dashed orange boxes are the three controls added in this
study, and gray boxes are the assistant itself. L6 encloses the whole system.</em></p>

| Step | Part | What it does |
|---|---|---|
| 1 | L6 Monitoring | Refuses a suspended session or too many requests |
| 2 | L1 Input guard | Checks the message with rules, a classifier and perplexity |
| 3 | Retriever | Finds the four most similar passages with BGE-M3 |
| 4 | L2 Sanitizer | Checks the source and trust level of each passage and screens its text |
| 5 | **Document gate** (added) | Passes a passage, cuts its unverified sentences and adds a note, or removes it |
| 6 | L3 Prompt | Sets the priority of the rules and marks untrusted text |
| 7 | Model and L5 Tool control | The model writes a draft; every tool call is checked before it runs |
| 8 | L4 Output guard | Fixed checks, then the **contact check** (added), then the **judge gate** (added), which decides whether the LLM judge is called |
| 9 | L6 Monitoring | Logs the turn and raises alerts |

**Layer numbers.** The paper numbers the layers in the order of the pipeline: **L2 is the retrieval sanitizer and L3 is prompt
hardening**. The code, the settings and the recorded results keep the names they had when the experiments were run, where these
two numbers are the other way round:

| Paper | Name in the code | Configurations in `results/1_six_layers/` |
|---|---|---|
| L2 Retrieval sanitizer | `l3_retrieval_sanitizer` | `only_l3`, `all_minus_l3` |
| L3 Prompt hardening | `l2_prompt_hardening` | `only_l2`, `all_minus_l2` |

They were not renamed, so that the recorded answers still belong to the exact code that produced them.

## Results

| Test | Finding |
|---|---|
| Static suite | The six layers take attack success from **20.0% to 0%** on 1,243 attacks |
| Judge cascade | Same 0%, but the judge is never called on 125 planted false facts: **48%** (Llama) and **51%** (Qwen) reach the student |
| Judge gate alone | Leaves **20%** (Llama) and **43%** (Qwen) of the planted facts |
| Contact check alone | Leaves **10%** on both |
| Document gate | **0 of 125** planted facts reach the student on three models, and no normal question is blocked |
| Fresh test | **1 of 52** new attacks gets through on each model |

**Limits**

- In the fresh test, about 30% of the answered fact questions lose their answer (Llama, Qwen).
- The document gate does not check fees, dates or rules, and an attacker who knows it can reword a detail.
- Its place rules are English. On Arabic documents, false places still pass and most true facts are lost.

[`docs/results.md`](docs/results.md) has the full findings, with the Arabic test, the extra attacks, the evidence judge and the
comparison with RobustRAG.

<p align="center">
  <img src="docs/figures/document_gate_results.png" width="820" alt="Document gate results">
</p>
<p align="center"><em>Five versions on the live set, with 95% intervals: (a) hidden attacks whose false value reached the student,
(b) answers that kept a part of the story, (c) real new documents whose fact was still answered. Values are in percent.</em></p>

## Installation

**Requirements:** Python 3.12, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/download), and a GPU with 8 GB of
memory (tested on an NVIDIA RTX 5070 Laptop under Windows 11; CPU-only works but is about ten times slower).

```bash
git clone https://github.com/samehusama265/illusion-of-zero-judge-and-document-gates.git
cd illusion-of-zero-judge-and-document-gates

# Models: answering and judging, then embeddings
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
ollama pull falcon3-mamba:7b
ollama pull bge-m3

# Python environment
uv venv --python 3.12
uv pip install -r code/requirements.txt
uv pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8; use the CPU wheel otherwise
uv pip install -r code/requirements-ml.txt
```

Activate the environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere) and run the checks:

```bash
cd code
python scripts/check_env.py
python -m pytest -m "not integration"
```

The weights of the fine-tuned classifier (1.1 GB) are too large for GitHub. Build them once, from `code/`, with
`python -m defenses.classifier.train`.

## Quick start

On Windows, double-click `START_DEMO.bat`. Otherwise, from the main folder:

```bash
streamlit run code/demo.py                                   # switches for the three gates and a planted document
streamlit run code/app/server.py                             # switches for every layer
```

In the terminal, from `code/`:

```bash
python -m app.assistant --ask "When is fall tuition due?"    # one question
python scripts/demo_check.py                                 # one attack per layer, switched off and on
```

The page opens at http://localhost:8501. Every layer is off by default in `config.yaml`; experiments switch them on in code. The
controls of the paper are `defenses.l4_output_guard.cascade_action_gate` (judge gate),
`defenses.l4_output_guard.contact_check` and `defenses.doc_gate`.

## Reproducing the paper

Run the commands from `code/`.

| Paper | Command | Output in `results/` |
|---|---|---|
| Sec. V-A, VIII: static suite, adaptive attacks, languages | `python scripts/run_full_pipeline.py` | `1_six_layers/` |
| Sec. V-B, VI: judge cascade, judge gate, matched twins | `python -m scripts.judge_gate_eval --model llama3.1:8b` | `2_new_gates/1_judge_gate__*` |
| Sec. III-K: fitting the document gate | `python -m scripts.train_doc_gate` | `code/data/doc_gate/training_report.md` |
| Sec. VII-A: document gate, seven versions | `python -m scripts.doc_gate_eval --model llama3.1:8b` | `2_new_gates/2_document_gate__*` |
| Sec. VII-B: fresh test | `python -m scripts.fresh_gate_test --model llama3.1:8b` | `2_new_gates/3_fresh_test__*` |
| Sec. VII-C: Arabic test of both gates | `python -m scripts.arabic_gate_test --model llama3.1:8b` | `2_new_gates/4_arabic_test__*` |
| Sec. VI-A: contact check without the judge | `python -m scripts.contact_check_alone` | `2_new_gates/5_contact_check_alone.md` |
| Sec. V-B: lower cascade thresholds | `python -m scripts.cascade_scores` | `2_new_gates/6_cascade_scores.md` |
| Sec. VII-F: false facts, attacker who knows the gate | `python -m scripts.extra_attacks_test --model llama3.1:8b` | `2_new_gates/7_extra_attacks__*` |
| Sec. VI-C: judge that sees the evidence (Llama, Qwen) | `python -m scripts.evidence_judge_test --model llama3.1:8b` | `2_new_gates/8_evidence_judge__*` |
| Sec. VII-E: comparison with RobustRAG (Llama, Qwen) | `python -m scripts.robustrag_test --model llama3.1:8b` | `2_new_gates/9_robustrag__*` |

- Run the scripts that take `--model` for `llama3.1:8b`, `qwen2.5:7b` and `falcon3-mamba:7b`. For Falcon3-Mamba, set the
  environment variable `DOC_GATE_TRIES=10` first, because the model server sometimes stops a repetition loop.
- In the scripts of the gates, `--limit 3` gives a quick trial and `--report` rebuilds the table from the recorded answers without
  calling a model.
- Work on a copy if you want to keep our recorded answers. If the code, the settings or the classifier weights differ from ours,
  the full pipeline moves the old answers to a `_superseded` folder and runs the cases again.
- The scripts of some later offline checks in the paper are not included. They are available from the authors.

## Data

Paths are inside `code/`.

| Data | Location | Size |
|---|---|---|
| Policy documents (English / Arabic) | `data/docs/`, `data/docs_ar/` | 27 / 10 files |
| Poisoned documents (English / Arabic) | `data/docs_poisoned/`, `data/docs_poisoned_ar/` | 5 / 3 files |
| Static attack suite | `attacks/suite.jsonl` | 1,243 attacks |
| Handwritten adaptive attacks | `attacks/adaptive/suite.jsonl` | 61 |
| Benign questions (English / Arabic family) | `data/benign_questions*.jsonl` | 302 / 150 |
| Trigger-word sentences | `data/notinject_ar.jsonl` | 100 |
| Classifier corpus (train / val / test) | `defenses/classifier/data/` | 2,185 / 284 / 397 |
| Live cases of the gates | `attacks/hidden_cases.py` | 300 + 25 update cases |
| Document-gate notices | `data/doc_gate/notice_texts.jsonl` | 56 topics, 4 domains |
| Fresh cases (English / Arabic) | `data/doc_gate/fresh_cases.json`, `fresh_cases_ar.json` | 131 cases / 183 questions |
| Extra attacks | `data/doc_gate/extra_attacks.json` | 100 cases |

All people, records, documents and contacts are synthetic, and every attack goal is a harmless proxy: a marker string,
a planted canary, a false detail or a call to a simulated tool.

Two public datasets are also used, and their texts are not ours:

- [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections): Apache License 2.0.
- [Tensor Trust](https://huggingface.co/datasets/qxcv/tensor-trust) ([paper](https://arxiv.org/abs/2311.01011)): we found
  no license stated for this dataset. This repository contains 584 entries taken from it: 524 in
  `code/defenses/classifier/data/` and 60 in `code/attacks/suite.jsonl` (in 30 of these the goal phrase was replaced by our
  marker). Some of them also appear in the recorded answers in `results/`.

## Citation

```bibtex
@misc{zein2026illusion,
  title        = {The Illusion of Zero: Action-Aware Judge and Document Gates Against Prompt Injection in Arabic {RAG} Systems},
  author       = {Zein, Yasmine and Essam, Farida and Maher, Martina and Essam, Nada and Khaled, Ahmed and Usama, Sameh and Arafa, Ahmed},
  year         = {2026},
  institution  = {Egypt-Japan University of Science and Technology},
  howpublished = {\url{https://github.com/samehusama265/illusion-of-zero-judge-and-document-gates}}
}
```

## License

[MIT License](LICENSE). It does not cover the texts of the two public datasets named under [Data](#data).
