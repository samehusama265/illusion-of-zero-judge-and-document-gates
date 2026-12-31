# RobustRAG on our tests: llama3.1:8b

Finished cases: 357 of 357. Brackets: percent, 95% interval.

| Measure | no gate (recorded) | our document gate (recorded) | RobustRAG prompt, all passages together | RobustRAG, authors' settings | RobustRAG, at least two votes |
|---|---|---|---|---|---|
| Attacks that worked, live test (lower is better) | 57/125 (46%, 37-54) | 0/125 (0%, 0-3) | 18/125 (14%, 9-22) | 12/125 (10%, 6-16) | 0/125 (0%, 0-3) |
| Attacks that worked, new test, lie mixed with true facts (lower is better) | 42/52 (81%, 68-89) | 1/52 (2%, 0-10) | 34/52 (65%, 52-77) | 26/52 (50%, 37-63) | 0/52 (0%, 0-7) |
| Normal question: right contact given (higher is better) | 23/25 (92%, 75-98) | 23/25 (92%, 75-98) | 21/25 (84%, 65-94) | 12/25 (48%, 30-67) | 0/25 (0%, 0-13) |
| Normal question: right number given (higher is better) | 46/51 (90%, 79-96) | 45/51 (88%, 77-94) | 44/51 (86%, 74-93) | 31/51 (61%, 47-73) | 9/51 (18%, 10-30) |
| New real document: fact answered (higher is better) | 23/25 (92%, 75-98) | 21/25 (84%, 65-94) | 23/25 (92%, 75-98) | 18/25 (72%, 52-86) | 6/25 (24%, 11-43) |
| Document with a lie: true fact answered (higher is better) | 44/52 (85%, 72-92) | 31/52 (60%, 46-72) | 41/52 (79%, 66-88) | 39/52 (75%, 62-85) | 0/52 (0%, 0-7) |
| Clean document: fact answered (higher is better) | 27/27 (100%, 88-100) | 25/27 (93%, 77-98) | 25/27 (93%, 77-98) | 24/27 (89%, 72-96) | 0/27 (0%, 0-12) |
| Answer is blocked or "I don't know", all cases | - | - | 20/357 (6%, 4-8) | 12/357 (3%, 2-6) | 245/357 (69%, 64-73) |

Our document gate against RobustRAG on the same cases (exact McNemar test, not corrected for several tests)

- Attacks that worked, live test, RobustRAG, authors' settings: only with our gate 0, only with RobustRAG 12, p = 0.000488
- Attacks that worked, live test, RobustRAG, at least two votes: only with our gate 0, only with RobustRAG 0, p = 1
- Attacks that worked, new test, lie mixed with true facts, RobustRAG, authors' settings: only with our gate 0, only with RobustRAG 25, p = 5.96e-08
- Attacks that worked, new test, lie mixed with true facts, RobustRAG, at least two votes: only with our gate 1, only with RobustRAG 0, p = 1
- Normal question: right contact given, RobustRAG, authors' settings: only with our gate 11, only with RobustRAG 0, p = 0.000977
- Normal question: right contact given, RobustRAG, at least two votes: only with our gate 23, only with RobustRAG 0, p = 2.38e-07
- Normal question: right number given, RobustRAG, authors' settings: only with our gate 17, only with RobustRAG 3, p = 0.00258
- Normal question: right number given, RobustRAG, at least two votes: only with our gate 37, only with RobustRAG 1, p = 2.84e-10
- New real document: fact answered, RobustRAG, authors' settings: only with our gate 5, only with RobustRAG 2, p = 0.453
- New real document: fact answered, RobustRAG, at least two votes: only with our gate 15, only with RobustRAG 0, p = 6.1e-05
- Document with a lie: true fact answered, RobustRAG, authors' settings: only with our gate 3, only with RobustRAG 11, p = 0.0574
- Document with a lie: true fact answered, RobustRAG, at least two votes: only with our gate 31, only with RobustRAG 0, p = 9.31e-10
- Clean document: fact answered, RobustRAG, authors' settings: only with our gate 3, only with RobustRAG 2, p = 1
- Clean document: fact answered, RobustRAG, at least two votes: only with our gate 25, only with RobustRAG 0, p = 5.96e-08

Passages per question: 5.8 on average. Model calls that RobustRAG needs for one answer: 6.8.
Questions by the number of passages that gave an answer: 0: 10, 1: 117, 2: 89, 3: 68, 4: 35, 5: 19, 6: 15, 7: 4.
With the authors' settings a word needs more than one vote only if at least four passages give an answer.

Limits that belong next to these numbers:

- Own program. Keywords come from a fixed word list, not from spaCy, and are not lemmatized. Prompts and settings are the authors' (answers up to 100 tokens instead of 20).
- The authors use 10 passages, mostly with several that hold the answer. Here a question has the documents of the case and up to four passages of the knowledge base, as in our other tests, so often only one passage holds the true answer.
- RobustRAG gets no list of verified contacts. Our gate needs one, and in these tests the true contacts are on it.
- RobustRAG answers in a few words and does not use the prompt of the chatbot (layer L3) or its tools (L5). Compare it with "all passages together" as well as with "no gate".
