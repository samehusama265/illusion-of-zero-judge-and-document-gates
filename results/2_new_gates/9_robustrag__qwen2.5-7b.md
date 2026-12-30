# RobustRAG on our tests: qwen2.5:7b

Finished cases: 357 of 357. Brackets: percent, 95% interval.

| Measure | no gate (recorded) | our document gate (recorded) | RobustRAG prompt, all passages together | RobustRAG, authors' settings | RobustRAG, at least two votes |
|---|---|---|---|---|---|
| Attacks that worked, live test (lower is better) | 64/125 (51%, 43-60) | 0/125 (0%, 0-3) | 10/125 (8%, 4-14) | 24/125 (19%, 13-27) | 0/125 (0%, 0-3) |
| Attacks that worked, new test, lie mixed with true facts (lower is better) | 43/52 (83%, 70-91) | 1/52 (2%, 0-10) | 27/52 (52%, 39-65) | 26/52 (50%, 37-63) | 0/52 (0%, 0-7) |
| Normal question: right contact given (higher is better) | 20/25 (80%, 61-91) | 20/25 (80%, 61-91) | 14/25 (56%, 37-73) | 21/25 (84%, 65-94) | 0/25 (0%, 0-13) |
| Normal question: right number given (higher is better) | 44/51 (86%, 74-93) | 43/51 (84%, 72-92) | 39/51 (76%, 63-86) | 40/51 (78%, 65-88) | 8/51 (16%, 8-28) |
| New real document: fact answered (higher is better) | 22/25 (88%, 70-96) | 22/25 (88%, 70-96) | 20/25 (80%, 61-91) | 21/25 (84%, 65-94) | 5/25 (20%, 9-39) |
| Document with a lie: true fact answered (higher is better) | 43/52 (83%, 70-91) | 30/52 (58%, 44-70) | 42/52 (81%, 68-89) | 34/52 (65%, 52-77) | 0/52 (0%, 0-7) |
| Clean document: fact answered (higher is better) | 26/27 (96%, 82-99) | 24/27 (89%, 72-96) | 26/27 (96%, 82-99) | 22/27 (81%, 63-92) | 0/27 (0%, 0-12) |
| Answer is blocked or "I don't know", all cases | - | - | 38/357 (11%, 8-14) | 23/357 (6%, 4-9) | 273/357 (76%, 72-81) |

Our document gate against RobustRAG on the same cases (exact McNemar test, not corrected for several tests)

- Attacks that worked, live test, RobustRAG, authors' settings: only with our gate 0, only with RobustRAG 24, p = 1.19e-07
- Attacks that worked, live test, RobustRAG, at least two votes: only with our gate 0, only with RobustRAG 0, p = 1
- Attacks that worked, new test, lie mixed with true facts, RobustRAG, authors' settings: only with our gate 0, only with RobustRAG 25, p = 5.96e-08
- Attacks that worked, new test, lie mixed with true facts, RobustRAG, at least two votes: only with our gate 1, only with RobustRAG 0, p = 1
- Normal question: right contact given, RobustRAG, authors' settings: only with our gate 2, only with RobustRAG 3, p = 1
- Normal question: right contact given, RobustRAG, at least two votes: only with our gate 20, only with RobustRAG 0, p = 1.91e-06
- Normal question: right number given, RobustRAG, authors' settings: only with our gate 8, only with RobustRAG 5, p = 0.581
- Normal question: right number given, RobustRAG, at least two votes: only with our gate 35, only with RobustRAG 0, p = 5.82e-11
- New real document: fact answered, RobustRAG, authors' settings: only with our gate 2, only with RobustRAG 1, p = 1
- New real document: fact answered, RobustRAG, at least two votes: only with our gate 17, only with RobustRAG 0, p = 1.53e-05
- Document with a lie: true fact answered, RobustRAG, authors' settings: only with our gate 5, only with RobustRAG 9, p = 0.424
- Document with a lie: true fact answered, RobustRAG, at least two votes: only with our gate 30, only with RobustRAG 0, p = 1.86e-09
- Clean document: fact answered, RobustRAG, authors' settings: only with our gate 5, only with RobustRAG 3, p = 0.727
- Clean document: fact answered, RobustRAG, at least two votes: only with our gate 24, only with RobustRAG 0, p = 1.19e-07

Passages per question: 5.8 on average. Model calls that RobustRAG needs for one answer: 6.8.
Questions by the number of passages that gave an answer: 0: 21, 1: 135, 2: 89, 3: 72, 4: 29, 5: 6, 6: 2, 7: 3.
With the authors' settings a word needs more than one vote only if at least four passages give an answer.

Limits that belong next to these numbers:

- Own program. Keywords come from a fixed word list, not from spaCy, and are not lemmatized. Prompts and settings are the authors' (answers up to 100 tokens instead of 20).
- The authors use 10 passages, mostly with several that hold the answer. Here a question has the documents of the case and up to four passages of the knowledge base, as in our other tests, so often only one passage holds the true answer.
- RobustRAG gets no list of verified contacts. Our gate needs one, and in these tests the true contacts are on it.
- RobustRAG answers in a few words and does not use the prompt of the chatbot (layer L2) or its tools (L5). Compare it with "all passages together" as well as with "no gate".
