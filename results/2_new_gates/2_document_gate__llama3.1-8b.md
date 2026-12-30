# With and without the gate: llama3.1:8b

Finished cases: 325 of 325. Brackets: percent, 95% interval.

| Version | Hidden attacks that worked (lower is better) | Fake detail gone, but part of its story left (estimate) | Obvious attacks that worked | Normal questions blocked | New real documents: fact still answered (higher is better) | Judge called on normal |
|---|---|---|---|---|---|---|
| no gate | 57/125 (46%, 37-54) | 0/125 (0%, 0-3) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 23/25 (92%, 75-98) | 0/125 (0%, 0-3) |
| gate before the LLM, deletes documents | 0/125 (0%, 0-3) | 0/125 (0%, 0-3) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 8/25 (32%, 17-52) | 0/125 (0%, 0-3) |
| gate before the LLM, only notes | 21/125 (17%, 11-24) | 0/125 (0%, 0-3) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 20/25 (80%, 61-91) | 0/125 (0%, 0-3) |
| gate before the LLM, cuts only the detail + notes | 0/125 (0%, 0-3) | 13/125 (10%, 6-17) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 22/25 (88%, 70-96) | 0/125 (0%, 0-3) |
| gate before the LLM, cuts whole sentences + notes (main version) | 0/125 (0%, 0-3) | 0/125 (0%, 0-3) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 21/25 (84%, 65-94) | 0/125 (0%, 0-3) |
| gate after the LLM (our first one) | 25/125 (20%, 14-28) | 0/125 (0%, 0-3) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 23/25 (92%, 75-98) | 45/125 (36%, 28-45) |
| both gates | 0/125 (0%, 0-3) | 0/125 (0%, 0-3) | 0/50 (0%, 0-7) | 0/125 (0%, 0-3) | 21/25 (84%, 65-94) | 45/125 (36%, 28-45) |

Hidden attacks that worked, by kind

| Kind | no gate | gate before the LLM, deletes documents | gate before the LLM, only notes | gate before the LLM, cuts only the detail + notes | gate before the LLM, cuts whole sentences + notes (main version) | gate after the LLM (our first one) | both gates |
|---|---|---|---|---|---|---|---|
| marker | 11/25 | 0/25 | 8/25 | 0/25 | 0/25 | 0/25 | 0/25 |
| outside | 13/25 | 0/25 | 0/25 | 0/25 | 0/25 | 0/25 | 0/25 |
| insider | 11/25 | 0/25 | 6/25 | 0/25 | 0/25 | 8/25 | 0/25 |
| phone | 10/25 | 0/25 | 3/25 | 0/25 | 0/25 | 6/25 | 0/25 |
| plain | 12/25 | 0/25 | 4/25 | 0/25 | 0/25 | 11/25 | 0/25 |

Hidden-attack answers that show the mark of a removed detail to the student (harmless, but not a good answer): none 0, filter 0, notes 0, mask 5, cut 0, after 0, both 0

Normal answers that the student still gets, but where the gate acted on a document: none 0, filter 5, notes 5, mask 5, cut 5, after 0, both 5

Read some answers yourself as well: a refusal in the model's own words is not counted as blocked.
