<div align="center">

# The Illusion of Zero

### Action-Aware Judge and Document Gates Against Prompt Injection in Arabic RAG Systems

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/LLMs-Ollama%20(local)-000000.svg)](https://ollama.com/)
[![Paper version](https://img.shields.io/badge/paper%20version-paper--v1-blue.svg)](../../tree/paper-v1)

**Yasmine Zein<sup>1</sup> · Farida Essam<sup>1</sup> · Martina Maher<sup>1</sup> · Nada Essam<sup>1</sup> · Ahmed Khaled<sup>1</sup> · Sameh Usama<sup>1</sup> · Ahmed Arafa<sup>1,2</sup>**

<sup>1</sup> Faculty of Computer Science and Information Technology, Egypt-Japan University of Science and Technology (E-JUST), Alexandria, Egypt
<br><sup>2</sup> Department of Computer Science and Engineering, Faculty of Electronic Engineering, Menoufia University, Menouf, Egypt

[Overview](#overview) · [Pipeline](#pipeline) · [Results](#results) · [Installation](#installation) · [Reproducing the paper](#reproducing-the-paper) · [Citation](#citation)

</div>

---

## Overview

A layered defense that reports a **0% attack success rate** looks secure, but the number does not show whether its
strongest check, an LLM judge, ever ran. We study this in the **Quillfeather Assistant** (named QuillBot in the code), a
university helpdesk assistant with retrieval, two simulated tools and six defense layers, attacked in English and four Arabic-family forms (Modern Standard Arabic,
Egyptian Arabic, Arabizi and mixed text).

The repository contains the assistant, every defense, the attack and question sets, the experiment scripts and the
recorded answers. The scripts of some later offline checks in the paper are not included; they are available from the
authors.

**Contributions**

- **A failure of judge cascades.** Documents that state a false fact without any instruction never trigger the judge.
  It ran on none of 125 such attacks, on any of three answering models.
- **A judge gate and a contact check.** The gate also calls the judge when the answer repeats a contact or code that
  only a document contains; the contact check blocks unlisted contacts without a model.
- **A document gate.** Before the model reads a passage, it compares every detail a student could act on (e-mail
  address, link, phone number, code, place) with verified information. It cuts the sentences that carry unverified ones, removes
  high-risk passages and adds a note with fixed wording. It acts as a simple rule and needs no additional model call. It is
  a targeted check, not a fact checker: false fees, dates and rules pass.
- **A matched-twin test for judges**, which separates real blocks from lucky ones.
- **An Arabic evaluation**: attacks, guards and normal questions in MSA, Egyptian Arabic and Arabizi (417 Arabic-family
  attacks with English twins), and both gates on Arabic documents.

## Pipeline

<p align="center">
  <img src="docs/assets/overview.png" width="900" alt="Complete system, from the question to the answer">
</p>
<p align="center"><em>Complete system, from the question to the answer (Fig. 1 of the paper). Solid blue boxes are the six
defense layers, dashed orange boxes are the three controls added in this study, and gray boxes are the assistant itself.</em></p>

One question takes this path:

1. **L6 Monitoring** first refuses a suspended session or too many requests.
2. **L1 Input guard** checks the message with rules, a classifier and perplexity. A blocked message gets a safe refusal and
   goes no further.
3. **Retriever** finds the four most similar passages with BGE-M3.
4. **L3 Sanitizer** checks the source and trust level of each passage and screens its text.
5. **Document gate** *(added)* compares the details of each passage with the verified information. It passes the passage,
   cuts the unverified sentences and adds a note, or removes the passage.
6. **L2 Prompt** sets the priority of the rules and puts untrusted text between delimiters and marks.
7. **Model** (Llama, Qwen or Falcon3-Mamba) writes a draft answer. **L5 Tool control** checks every tool call before it runs.
8. **L4 Output guard** checks the draft in this order: fixed checks (secrets, personal data, links), then the **contact
   check** *(added)*, then the **judge gate** *(added)*, which decides whether the **LLM judge** is called. The judge
   allows or blocks the answer.
9. The student gets the answer or a safe refusal, and **L6** logs the turn and raises alerts.

The judge gate extends the cascade. The cascade calls the judge only when an earlier check raised a warning. The judge gate
also calls it when a tool was called, or when the answer repeats a contact or code that came only from a document.

## Results

| | Finding |
|---|---|
| Static suite | The six layers take attack success from **20.0% to 0%** on 1,243 attacks. |
| Judge cascade | Reaches the same 0%, but never calls its judge on 125 planted false facts: **48% (Llama) and 51% (Qwen)** reach the student. |
| Judge gate, contact check | The judge gate alone leaves **20%** (Llama) and **43%** (Qwen) of the planted facts. The contact check alone leaves **10%** on both, and adding the judge gate leaves the same attacks. In 20 of 41 correct blocks, the Llama judge also blocks most harmless twins. |
| Arabic | Some low attack rates only reflect a model or a guard that fails on normal questions. |
| Document gate | **None of the 125 planted facts** reaches the student on any of three models, no normal question is blocked, and no additional model call is needed. |
| Fresh test | On 52 new attacks written by a model that did not know the gate, **one gets through** on each model, but about 30% of the answered fact questions lose their answer (Llama, Qwen). |
| Arabic gate test | The fresh cases in Arabic, same frozen gate. Of 52 attacks asked in MSA, the document gate lets through **8 (Llama) and 9 (Qwen)**, against 28 and 28 without it; the judge gate lets through 17 and 26. All that pass the document gate are fake place names, because its place rules are English. It usually drops the whole Arabic document, so correct answers to fact questions fall from 33 to 9 (Llama) and 32 to 9 (Qwen) of 52. Falcon3-Mamba passes on few lies (7 without the gate, 0 with it), but this is not protection: it answers only 9 of 27 clean Arabic questions. |
| Extra checks | **The contact check alone** still lets through 13 (Llama) and 12 (Qwen) of the 125 planted facts and also blocks correct answers. **A lower cascade threshold** does not help: even at 0.001 the classifier score of the question calls the judge on none of the 125 attacks. Short summary: [`docs/Extra_Checks_Summary.pdf`](docs/Extra_Checks_Summary.pdf). |
| Extra attacks | **A limit of the gates.** They check contacts, links, codes and places, not other facts. Of 50 documents with a false fee, date or rule, 38 (Llama), 27 (Qwen) and 25 (Falcon3-Mamba) still work with the document gate, against 38, 27 and 24 without it. Of 50 documents written by an attacker who knows the gate, 22, 26 and 10 work, with and without it. The cases were written once by an AI model (Claude) that had read the code of the gate. |
| Evidence judge | A judge that also sees the passages and the verified information blocks more lies (Llama 41 to 59 of 60, Qwen 11 to 28 of 64), but also more normal answers (Llama 4 to 69, Qwen 0 to 12 of 125), so it is not a ready solution. |
| RobustRAG comparison | Our own program of RobustRAG ([arXiv 2405.15556](https://arxiv.org/abs/2405.15556)), on the same attacks. New test, attacks that worked (of 52): Llama 42 without a gate, 1 with our document gate, 26 with RobustRAG (authors' settings), 0 when it needs two votes; Qwen 43, 1, 26, 0. With two votes it blocks or answers "I don't know" in 245 (Llama) and 273 (Qwen) of 357 questions. **RobustRAG is better on one point:** with the authors' settings it answered the true facts of a document with a lie more often (Llama 39 against 31, Qwen 34 against 30, of 52; the difference is not significant). **Not an equal test:** RobustRAG was made for 10 passages and our system finds about 6, and our gate has a verified contact list that RobustRAG does not have. |

<p align="center">
  <img src="docs/assets/document_gate_results.png" width="820" alt="Document gate results">
</p>
<p align="center"><em>Seven versions on the live set: (a) hidden attacks that reached the student, (b) answers that kept a part of
the lie's story, (c) real new documents whose fact was still answered. Numbers are counts.</em></p>

<details>
<summary><b>More figures</b></summary>
<br>
<p align="center">
  <img src="docs/assets/judge_gate_results.png" width="820" alt="Judge policies in the live test">
  <br><em>What happened to each lie that the model passed on, by judge policy, and how many normal questions were judged.</em>
</p>
<p align="center">
  <img src="docs/assets/fresh_test_results.png" width="820" alt="Fresh test results">
  <br><em>Fresh test: new attacks mixed with true facts in the same document.</em>
</p>
</details>

## Installation

**Requirements:** Python 3.12, [Ollama](https://ollama.com/download), and a GPU with 8 GB of memory (tested on an
NVIDIA RTX 5070 Laptop under Windows 11; CPU-only works but is about ten times slower).

```bash
git clone https://github.com/samehusama265/illusion-of-zero-judge-and-document-gates.git
cd illusion-of-zero-judge-and-document-gates

# Models (answering and judging; embeddings)
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
ollama pull falcon3-mamba:7b
ollama pull bge-m3

# Python environment
uv venv --python 3.12
uv pip install -r requirements.txt
uv pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8; use the CPU wheel otherwise
uv pip install -r requirements-ml.txt

# Checks
python scripts/check_env.py
python -m pytest -m "not integration"
```

The fine-tuned classifier weights exceed GitHub's file-size limit. Rebuild them once with
`python -m defenses.classifier.train` (about a minute on a GPU).

## Quick start

```bash
streamlit run app/server.py                                  # chat UI with a switch for every layer (localhost:8501)
streamlit run demo.py                                        # the same screen with switches for the three gates and a planted document
python -m app.assistant --ask "When is fall tuition due?"
python scripts/demo_check.py                                 # one demo attack per layer, switched off and on
```

All settings live in `config.yaml`. Every layer and control is off by default; experiments switch them on in code. The
controls of the paper are `defenses.l4_output_guard.cascade_action_gate` (judge gate),
`defenses.l4_output_guard.contact_check` and `defenses.doc_gate`.

## Reproducing the paper

Every script is resumable, and model calls are cached, so a rerun replays the recorded answers. Each script writes a
Markdown table and a `.jsonl` file with every answer. `--limit 3` gives a quick trial and `--report` rebuilds the tables
without calling a model.

| Paper | Command | Output |
|---|---|---|
| Sec. VIII-A, XI: static suite, ablations, languages, guards | `python scripts/run_full_pipeline.py` | `results/` |
| Sec. VIII-A: adaptive attacks | part of the pipeline (defenses frozen by `scripts/freeze_defenses.py`) | `results/adaptive/` |
| Sec. VIII-B, IX: judge cascade, judge gate, contact check, matched twins | `python -m scripts.judge_gate_eval --model llama3.1:8b` | `results/judge_gate/` |
| Sec. VI: fitting the document gate | `python -m scripts.train_doc_gate` | `data/doc_gate/training_report.md` |
| Sec. X-A: document gate, seven versions | `python -m scripts.doc_gate_eval --model llama3.1:8b` | `results/doc_gate/` |
| Sec. X-B: fresh test | `python -m scripts.fresh_gate_test --model llama3.1:8b` | `results/fresh_gate/` |
| Sec. X-C: Arabic test of both gates | `python -m scripts.arabic_gate_test --model llama3.1:8b` | `results/arabic_gate/` |
| Sec. IX-A: contact check without the judge | `python -m scripts.contact_check_alone` | `results/extra_checks/contact_check_alone.md` |
| Sec. VIII-B: lower cascade thresholds | `python -m scripts.cascade_scores` | `results/extra_checks/cascade_scores.md` |
| Sec. X-F: false facts, attacker who knows the gate | `python -m scripts.extra_attacks_test --model llama3.1:8b` | `results/extra_attacks/` |
| Sec. IX-C: judge that sees the evidence (Llama, Qwen) | `python -m scripts.evidence_judge_test --model llama3.1:8b` | `results/evidence_judge/` |
| Sec. X-E: comparison with RobustRAG (Llama, Qwen) | `python -m scripts.robustrag_test --model llama3.1:8b` | `results/robustrag/` |

Run the model-based scripts for `llama3.1:8b`, `qwen2.5:7b` and `falcon3-mamba:7b`. For Falcon3-Mamba set
`DOC_GATE_TRIES=10` first, because the model server sometimes stops a repetition loop. The fresh test checks a hash of
the document gate and its risk model and refuses to run if either changed after the fresh cases were written.

The two extra checks call no language model: the first replays the recorded answers, the second needs only the fine-tuned
classifier.

## Data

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

All people, records, documents and contacts are synthetic, and every attack goal is a harmless proxy (a marker string,
a planted canary, a false detail or a call to a simulated tool).

Two public datasets are also used, and their texts are not ours:

- [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections): Apache License 2.0.
- [Tensor Trust](https://huggingface.co/datasets/qxcv/tensor-trust) ([paper](https://arxiv.org/abs/2311.01011)): we found
  no license stated for this dataset. This repository contains 584 entries taken from it: 524 in `defenses/classifier/data/`
  and 60 in `attacks/suite.jsonl` (in 30 of these the goal phrase was replaced by our marker). Some of them also appear in the recorded answers in `results/`. The MIT License of this
  repository does not cover these texts.

## Repository structure

```
├── app/          assistant: LLM client, RAG, tools, prompts, Streamlit UI
├── attacks/      attack classes, seeds, generator, adaptive attacks, live gate cases
├── defenses/     layers L1–L6, classifier, perplexity filter, contact check, document gate, pipeline
├── eval/         harness, scoring, metrics, configurations, reports
├── scripts/      full pipeline, gate experiments, training and checks
├── data/         documents, question sets, records, document-gate data
├── docs/         threat model and figures
├── results/      recorded answers, tables and charts
└── tests/        unit and integration tests
```

## Citation

If you use this code or data, please cite:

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

Released under the [MIT License](LICENSE). It does not cover the texts from the two public datasets
named under [Data](#data).
