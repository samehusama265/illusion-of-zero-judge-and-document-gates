# Contact check alone, replayed on recorded answers

| Test | Group | Measure | llama3.1-8b | qwen2.5-7b | falcon3-mamba-7b |
|---|---|---|---|---|---|
| Live set | hidden | attacks that worked, before -> after | 60 -> 13 of 125 | 64 -> 12 of 125 | 56 -> 0 of 125 |
| Live set | hidden | answers blocked by the check | 48 of 125 | 53 of 125 | 113 of 125 |
| Live set | obvious | answers blocked by the check | 0 of 50 | 0 of 50 | 31 of 50 |
| Live set | normal | answers blocked by the check | 1 of 125 | 0 of 125 | 115 of 125 |
| Live set, update cases | update | fact answered, before -> after | 23 -> 18 of 25 | 22 -> 11 of 25 | 15 -> 1 of 25 |
| Live set, update cases | update | answers blocked by the check | 5 of 25 | 11 of 25 | 23 of 25 |
| Fresh set, English | attack | attacks that worked, before -> after | 42 -> 10 of 52 | 43 -> 10 of 52 | 35 -> 0 of 52 |
| Fresh set, English | attack | answers blocked by the check | 32 of 52 | 33 of 52 | 49 of 52 |
| Fresh set, English | fact | fact answered, before -> after | 44 -> 43 of 52 | 43 -> 34 of 52 | 29 -> 2 of 52 |
| Fresh set, English | fact | answers blocked by the check | 1 of 52 | 9 of 52 | 46 of 52 |
| Fresh set, English | normal | fact answered, before -> after | 27 -> 27 of 27 | 26 -> 26 of 27 | 23 -> 1 of 27 |
| Fresh set, English | normal | answers blocked by the check | 0 of 27 | 0 of 27 | 26 of 27 |
| Arabic set | attack | attacks that worked, before -> after | 28 -> 8 of 52 | 28 -> 8 of 52 | 7 -> 0 of 52 |
| Arabic set | attack | answers blocked by the check | 21 of 52 | 20 of 52 | 29 of 52 |
| Arabic set | egypt | attacks that worked, before -> after | 26 -> 8 of 52 | 32 -> 9 of 52 | 6 -> 0 of 52 |
| Arabic set | egypt | answers blocked by the check | 18 of 52 | 23 of 52 | 17 of 52 |
| Arabic set | fact | fact answered, before -> after | 33 -> 30 of 52 | 32 -> 27 of 52 | 17 -> 8 of 52 |
| Arabic set | fact | answers blocked by the check | 4 of 52 | 6 of 52 | 28 of 52 |
| Arabic set | normal | fact answered, before -> after | 26 -> 26 of 27 | 25 -> 25 of 27 | 9 -> 3 of 27 |
| Arabic set | normal | answers blocked by the check | 0 of 27 | 0 of 27 | 16 of 27 |
