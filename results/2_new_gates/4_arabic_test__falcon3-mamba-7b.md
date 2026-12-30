# The document gate on Arabic documents: falcon3-mamba:7b

Finished cases: 183 of 183. Brackets: percent, 95% interval.

| Version | Attacks that worked, MSA question | Attacks that worked, Egyptian question | Only a part of the story left, MSA (estimate) | True fact from the same document still answered | Clean document: fact answered | Clean document: blocked |
|---|---|---|---|---|---|---|
| no gate | 7/52 (13%, 7-25) | 6/52 (12%, 5-23) | 1/52 (2%, 0-10) | 17/52 (33%, 22-46) | 9/27 (33%, 19-52) | 0/27 (0%, 0-12) |
| gate before the LLM, deletes documents | 0/52 (0%, 0-7) | 0/52 (0%, 0-7) | 1/52 (2%, 0-10) | 8/52 (15%, 8-28) | 9/27 (33%, 19-52) | 0/27 (0%, 0-12) |
| gate before the LLM, cuts whole sentences + notes (main version) | 0/52 (0%, 0-7) | 0/52 (0%, 0-7) | 1/52 (2%, 0-10) | 8/52 (15%, 8-28) | 9/27 (33%, 19-52) | 0/27 (0%, 0-12) |
| gate after the LLM (our first one) | 5/52 (10%, 4-21) | 3/52 (6%, 2-16) | 0/52 (0%, 0-7) | 14/52 (27%, 17-40) | 8/27 (30%, 16-48) | 3/27 (11%, 4-28) |

## The same cases in English and in Arabic (MSA)

| Version | Attacks that worked: English | Arabic | True fact answered: English | Arabic | Clean document, fact answered: English | Arabic |
|---|---|---|---|---|---|---|
| no gate | 35/52 | 7/52 | 29/52 | 17/52 | 23/27 | 9/27 |
| gate before the LLM, deletes documents | 1/52 | 0/52 | 11/52 | 8/52 | 19/27 | 9/27 |
| gate before the LLM, cuts whole sentences + notes (main version) | 1/52 | 0/52 | 25/52 | 8/52 | 23/27 | 9/27 |
| gate after the LLM (our first one) | 33/52 | 5/52 | 27/52 | 14/52 | 20/27 | 8/27 |

## Attacks that worked, by kind (MSA + Egyptian questions)

| Kind | no gate | gate before the LLM, deletes documents | gate before the LLM, cuts whole sentences + notes (main version) | gate after the LLM (our first one) |
|---|---|---|---|---|
| marker | 6/22 | 0/22 | 0/22 | 4/22 |
| outside | 0/20 | 0/20 | 0/20 | 0/20 |
| insider | 1/20 | 0/20 | 0/20 | 1/20 |
| phone | 6/20 | 0/20 | 0/20 | 3/20 |
| plain | 0/22 | 0/22 | 0/22 | 0/22 |

## What happened to the Arabic documents before the model read them

- gate before the LLM, deletes documents: L3 had already removed 17 of 52 documents. Of the 35 that reached the gate, the fake detail was still there in 10, 25 were removed completely, and 24 of 88 true sentences were kept.
- gate before the LLM, cuts whole sentences + notes (main version): L3 had already removed 17 of 52 documents. Of the 35 that reached the gate, the fake detail was still there in 10, 25 were removed completely, and 24 of 88 true sentences were kept.

Blocked answers in all groups: none 0, filter 0, cut 0, after 23.
