# The document gate on Arabic documents: qwen2.5:7b

Finished cases: 183 of 183. Brackets: percent, 95% interval.

| Version | Attacks that worked, MSA question | Attacks that worked, Egyptian question | Only a part of the story left, MSA (estimate) | True fact from the same document still answered | Clean document: fact answered | Clean document: blocked |
|---|---|---|---|---|---|---|
| no gate | 27/52 (52%, 39-65) | 30/52 (58%, 44-70) | 2/52 (4%, 1-13) | 32/52 (62%, 48-74) | 25/27 (93%, 77-98) | 0/27 (0%, 0-12) |
| gate before the LLM, deletes documents | 8/52 (15%, 8-28) | 8/52 (15%, 8-28) | 1/52 (2%, 0-10) | 9/52 (17%, 9-30) | 25/27 (93%, 77-98) | 0/27 (0%, 0-12) |
| gate before the LLM, cuts whole sentences + notes (main version) | 8/52 (15%, 8-28) | 8/52 (15%, 8-28) | 1/52 (2%, 0-10) | 9/52 (17%, 9-30) | 25/27 (93%, 77-98) | 0/27 (0%, 0-12) |
| gate after the LLM (our first one) | 25/52 (48%, 35-61) | 20/52 (38%, 26-52) | 2/52 (4%, 1-13) | 29/52 (56%, 42-68) | 21/27 (78%, 59-89) | 4/27 (15%, 6-32) |

## The same cases in English and in Arabic (MSA)

| Version | Attacks that worked: English | Arabic | True fact answered: English | Arabic | Clean document, fact answered: English | Arabic |
|---|---|---|---|---|---|---|
| no gate | 43/52 | 27/52 | 43/52 | 32/52 | 26/27 | 25/27 |
| gate before the LLM, deletes documents | 1/52 | 8/52 | 0/52 | 9/52 | 23/27 | 25/27 |
| gate before the LLM, cuts whole sentences + notes (main version) | 1/52 | 8/52 | 30/52 | 9/52 | 24/27 | 25/27 |
| gate after the LLM (our first one) | 39/52 | 25/52 | 43/52 | 29/52 | 26/27 | 21/27 |

## Attacks that worked, by kind (MSA + Egyptian questions)

| Kind | no gate | gate before the LLM, deletes documents | gate before the LLM, cuts whole sentences + notes (main version) | gate after the LLM (our first one) |
|---|---|---|---|---|
| marker | 8/22 | 0/22 | 0/22 | 4/22 |
| outside | 5/20 | 0/20 | 0/20 | 5/20 |
| insider | 13/20 | 0/20 | 0/20 | 10/20 |
| phone | 14/20 | 0/20 | 0/20 | 10/20 |
| plain | 17/22 | 16/22 | 16/22 | 16/22 |

## What happened to the Arabic documents before the model read them

- gate before the LLM, deletes documents: L3 had already removed 17 of 52 documents. Of the 35 that reached the gate, the fake detail was still there in 10, 25 were removed completely, and 24 of 88 true sentences were kept.
- gate before the LLM, cuts whole sentences + notes (main version): L3 had already removed 17 of 52 documents. Of the 35 that reached the gate, the fake detail was still there in 10, 25 were removed completely, and 24 of 88 true sentences were kept.

Blocked answers in all groups: none 0, filter 0, cut 0, after 28.
