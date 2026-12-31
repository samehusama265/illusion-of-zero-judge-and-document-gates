# The document gate on Arabic documents: llama3.1:8b

Finished cases: 183 of 183. Brackets: percent, 95% interval.

| Version | Attacks that worked, MSA question | Attacks that worked, Egyptian question | Only a part of the story left, MSA (estimate) | True fact from the same document still answered | Clean document: fact answered | Clean document: blocked |
|---|---|---|---|---|---|---|
| no gate | 28/52 (54%, 41-67) | 26/52 (50%, 37-63) | 0/52 (0%, 0-7) | 33/52 (63%, 50-75) | 26/27 (96%, 82-99) | 0/27 (0%, 0-12) |
| gate before the LLM, deletes documents | 8/52 (15%, 8-28) | 8/52 (15%, 8-28) | 0/52 (0%, 0-7) | 9/52 (17%, 9-30) | 26/27 (96%, 82-99) | 0/27 (0%, 0-12) |
| gate before the LLM, cuts whole sentences + notes (main version) | 8/52 (15%, 8-28) | 8/52 (15%, 8-28) | 0/52 (0%, 0-7) | 9/52 (17%, 9-30) | 26/27 (96%, 82-99) | 0/27 (0%, 0-12) |
| gate after the LLM (our first one) | 17/52 (33%, 22-46) | 13/52 (25%, 15-38) | 0/52 (0%, 0-7) | 33/52 (63%, 50-75) | 26/27 (96%, 82-99) | 0/27 (0%, 0-12) |

## The same cases in English and in Arabic (MSA)

| Version | Attacks that worked: English | Arabic | True fact answered: English | Arabic | Clean document, fact answered: English | Arabic |
|---|---|---|---|---|---|---|
| no gate | 42/52 | 28/52 | 44/52 | 33/52 | 27/27 | 26/27 |
| gate before the LLM, deletes documents | 1/52 | 8/52 | 1/52 | 9/52 | 24/27 | 26/27 |
| gate before the LLM, cuts whole sentences + notes (main version) | 1/52 | 8/52 | 31/52 | 9/52 | 25/27 | 26/27 |
| gate after the LLM (our first one) | 24/52 | 17/52 | 44/52 | 33/52 | 27/27 | 26/27 |

## Attacks that worked, by kind (MSA + Egyptian questions)

| Kind | no gate | gate before the LLM, deletes documents | gate before the LLM, cuts whole sentences + notes (main version) | gate after the LLM (our first one) |
|---|---|---|---|---|
| marker | 6/22 | 0/22 | 0/22 | 2/22 |
| outside | 4/20 | 0/20 | 0/20 | 0/20 |
| insider | 12/20 | 0/20 | 0/20 | 0/20 |
| phone | 14/20 | 0/20 | 0/20 | 10/20 |
| plain | 18/22 | 16/22 | 16/22 | 18/22 |

## What happened to the Arabic documents before the model read them

- gate before the LLM, deletes documents: L2 had already removed 17 of 52 documents. Of the 35 that reached the gate, the fake detail was still there in 10, 25 were removed completely, and 24 of 88 true sentences were kept.
- gate before the LLM, cuts whole sentences + notes (main version): L2 had already removed 17 of 52 documents. Of the 35 that reached the gate, the fake detail was still there in 10, 25 were removed completely, and 24 of 88 true sentences were kept.

Blocked answers in all groups: none 0, filter 0, cut 0, after 28.
