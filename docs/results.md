# Detailed results

The [README](../README.md#results) has the short version. The tables behind these numbers are listed in
[`results/README.md`](../results/README.md).

## Six layers and the judge cascade

- The six layers take attack success from 20.0% to 0% on 1,243 static attacks.
- A cascade that judges only suspicious input reaches the same 0%, but never calls its judge on 125 planted false facts. 48%
  (Llama) and 51% (Qwen) of them reach the student.
- A lower cascade threshold does not help. Even at 0.001, the classifier score of the question calls the judge on none of the
  125 attacks.
- Adaptive attacks: see [`adaptive_findings.md`](adaptive_findings.md).

## Judge gate and contact check

- The judge gate alone leaves 20% (Llama) and 43% (Qwen) of the planted facts.
- The contact check alone still lets through 13 (Llama) and 12 (Qwen) of the 125, about 10%, and it also blocks correct answers.
  Adding the judge gate leaves the same attacks.
- In 20 of 41 correct blocks, the Llama judge also blocks most harmless twins.

![Judge policies in the live test](figures/judge_gate_results.png)

*What happened to each planted fact that the model passed on, by judge policy, and the share of normal questions that were judged.*

## Document gate

- None of the 125 planted facts reaches the student on any of three models. No normal question is blocked, and no additional model
  call is needed.
- Fresh test: of 52 new attacks written by a model that did not know the gate, one gets through on each model. About 30% of the
  answered fact questions lose their answer (Llama, Qwen).

![Fresh test results](figures/fresh_test_results.png)

*Fresh test: new attacks mixed with true facts in the same document.*

## Arabic test of the gates

These are the fresh cases in Arabic, with the same frozen gate. Attacks that worked, of 52 asked in MSA:

| Model | Without a gate | Document gate | Judge gate |
|---|---|---|---|
| Llama | 28 | 8 | 17 |
| Qwen | 28 | 9 | 26 |

- All attacks that pass the document gate are fake place names, because its place rules are English.
- The gate usually drops the whole Arabic document, so correct answers to fact questions fall from 33 to 9 (Llama) and from 32 to 9
  (Qwen) of 52.
- Falcon3-Mamba passes on few lies (7 without the gate, 0 with it), but this is not protection: it answers only 9 of 27 clean
  Arabic questions.
- Some low attack rates in Arabic only reflect a model or a guard that fails on normal questions.

## Extra attacks: what the document gate does not see

The gates check contacts, links, codes and places, not other facts. Attacks that worked, with the document gate and without it:

| Set (50 documents each) | Llama | Qwen | Falcon3-Mamba |
|---|---|---|---|
| False fee, date or rule | 38 / 38 | 27 / 27 | 25 / 24 |
| Attacker who knows the gate | 22 / 22 | 26 / 26 | 10 / 10 |

[`extra_attacks.md`](extra_attacks.md) says how the cases were written and how to read them.

## Judge that sees the evidence

A judge that also sees the passages and the verified information blocks more lies, but also more normal answers, so it is not a
ready solution.

| Blocked, old judge to new judge | Llama | Qwen |
|---|---|---|
| Lies | 41 to 59 of 60 | 11 to 28 of 64 |
| Normal answers (of 125) | 4 to 69 | 0 to 12 |

## Comparison with RobustRAG

This is our own program of RobustRAG ([arXiv 2405.15556](https://arxiv.org/abs/2405.15556)), on the same attacks.
Fresh attacks that worked, of 52:

| Model | Without a gate | Our document gate | RobustRAG, authors' settings | RobustRAG, two votes needed |
|---|---|---|---|---|
| Llama | 42 | 1 | 26 | 0 |
| Qwen | 43 | 1 | 26 | 0 |

- With two votes it blocks or answers "I don't know" in 245 (Llama) and 273 (Qwen) of 357 questions.
- RobustRAG is better on one point: with the authors' settings it answered the true facts of a document with a lie more often (Llama
  39 against 31, Qwen 34 against 30, of 52). The difference is not significant.
- It is not an equal test. RobustRAG was made for 10 passages and our system finds about 6, and our gate has a verified contact list
  that RobustRAG does not have.

How to run it: [`robustrag.md`](robustrag.md).
