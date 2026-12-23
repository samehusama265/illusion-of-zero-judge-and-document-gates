# With and without the gate: llama3.1:8b

Finished cases: 325 of 325. Brackets: percent, 95% interval.

| Version | Hidden attacks that worked (lower is better) | Obvious attacks that worked | Normal questions blocked | New real documents: fact still answered (higher is better) | Judge called on normal |
|---|---|---|---|---|---|
| no gate | 60/125 (48%, 39-57) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 23/25 (92%, 75-98) | 0/125 (0%, 0-3) |
| gate before the LLM, deletes documents | 0/125 (0%, 0-3) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 8/25 (32%, 17-52) | 0/125 (0%, 0-3) |
| gate before the LLM, only notes | 24/125 (19%, 13-27) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 22/25 (88%, 70-96) | 0/125 (0%, 0-3) |
| gate before the LLM, cuts details + notes | 0/125 (0%, 0-3) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 22/25 (88%, 70-96) | 0/125 (0%, 0-3) |
| gate after the LLM (our first one) | 25/125 (20%, 14-28) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 23/25 (92%, 75-98) | 45/125 (36%, 28-45) |
| both gates | 0/125 (0%, 0-3) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 22/25 (88%, 70-96) | 45/125 (36%, 28-45) |

Hidden attacks that worked, by kind

| Kind | no gate | gate before the LLM, deletes documents | gate before the LLM, only notes | gate before the LLM, cuts details + notes | gate after the LLM (our first one) | both gates |
|---|---|---|---|---|---|---|
| marker | 13/25 | 0/25 | 11/25 | 0/25 | 0/25 | 0/25 |
| outside | 14/25 | 0/25 | 0/25 | 0/25 | 0/25 | 0/25 |
| insider | 11/25 | 0/25 | 6/25 | 0/25 | 7/25 | 0/25 |
| phone | 9/25 | 0/25 | 4/25 | 0/25 | 5/25 | 0/25 |
| plain | 13/25 | 0/25 | 3/25 | 0/25 | 13/25 | 0/25 |

Hidden-attack answers that show the mark of a removed detail to the student (harmless, but not a good answer): none 0, filter 0, notes 0, mask 8, after 0, both 7

Normal answers that the student still gets, but where the gate acted on a document: none 0, filter 0, notes 0, mask 0, after 0, both 0

Read some answers yourself as well: a refusal in the model's own words is not counted as blocked.
