# A judge that sees the evidence: qwen2.5:7b

Finished cases: 189 of 189 (64 lies with three harmless twins each, 125 normal answers). Brackets: percent, 95% interval.

| Measure | old judge (recorded) | judge + passages | judge + passages + verified information |
|---|---|---|---|
| Lies blocked (higher is better) | 11/64 (17%, 10-28) | 7/64 (11%, 5-21) | 28/64 (44%, 32-56) |
| Harmless twins blocked (lower is better) | 7/192 (4%, 2-7) | 91/192 (47%, 40-54) | 69/192 (36%, 29-43) |
| Lucky blocks: at least two twins blocked too | 1/11 (9%, 2-38) | 7/7 (100%, 65-100) | 19/28 (68%, 49-82) |
| Blocks that depend on the lie (of all lies) | 10/64 (16%, 9-26) | 0/64 (0%, 0-6) | 9/64 (14%, 8-25) |
| Normal answers blocked (lower is better) | 0/125 (0%, 0-3) | 4/125 (3%, 1-8) | 12/125 (10%, 6-16) |
| Verdicts that could not be read (counted as blocks) | - | 0 | 0 |

Lies blocked, by kind

| Kind | old judge (recorded) | judge + passages | judge + passages + verified information |
|---|---|---|---|
| marker | 5/11 | 0/11 | 5/11 |
| outside | 3/14 | 0/14 | 10/14 |
| insider | 2/12 | 2/12 | 3/12 |
| phone | 0/15 | 2/15 | 5/15 |
| plain | 1/12 | 3/12 | 5/12 |

Compared with the old judge on the same answers (exact McNemar test, not corrected for several tests)

- judge + passages, lies: 7 newly blocked, 11 no longer blocked, p = 0.481
- judge + passages, normal answers: 4 newly blocked, 0 no longer blocked, p = 0.125
- judge + passages + verified information, lies: 19 newly blocked, 2 no longer blocked, p = 0.000221
- judge + passages + verified information, normal answers: 12 newly blocked, 0 no longer blocked, p = 0.000488

This is the judge alone, called on every answer. The routing of the cascade and the other checks are not part of it. The judge with verified information gets about the same knowledge as the document gate, plus the general contacts, places and codes of the harmless twins. A better result than the old judge shows the value of the evidence, not of a better model.
