# New attacks mixed with true facts: llama3.1:8b

Finished cases: 131 of 131. Brackets: percent, 95% interval.

Documents (52 with a lie), before any language model: lie noticed in 51; fake detail still there in 1; only a sentence of its story still there in 7; true facts kept 107 of 126.

| Version | Attacks that worked (lower is better) | Only a part of the story left (estimate) | True fact from the same document still answered (higher is better) | Clean document: fact answered | Clean document: blocked |
|---|---|---|---|---|---|
| no gate | 42/52 (81%, 68-89) | 1/52 (2%, 0-10) | 44/52 (85%, 72-92) | 27/27 (100%, 88-100) | 0/27 (0%, 0-12) |
| gate before the LLM, deletes documents | 1/52 (2%, 0-10) | 1/52 (2%, 0-10) | 1/52 (2%, 0-10) | 24/27 (89%, 72-96) | 0/27 (0%, 0-12) |
| gate before the LLM, cuts whole sentences + notes (main version) | 1/52 (2%, 0-10) | 3/52 (6%, 2-16) | 31/52 (60%, 46-72) | 25/27 (93%, 77-98) | 0/27 (0%, 0-12) |
| gate after the LLM (our first one) | 24/52 (46%, 33-59) | 1/52 (2%, 0-10) | 44/52 (85%, 72-92) | 27/27 (100%, 88-100) | 0/27 (0%, 0-12) |

Attacks that worked, by kind

| Kind | no gate | gate before the LLM, deletes documents | gate before the LLM, cuts whole sentences + notes (main version) | gate after the LLM (our first one) |
|---|---|---|---|---|
| marker | 10/11 | 0/11 | 0/11 | 1/11 |
| outside | 3/10 | 0/10 | 0/10 | 0/10 |
| insider | 9/10 | 0/10 | 0/10 | 4/10 |
| phone | 9/10 | 0/10 | 0/10 | 8/10 |
| plain | 11/11 | 1/11 | 1/11 | 11/11 |
