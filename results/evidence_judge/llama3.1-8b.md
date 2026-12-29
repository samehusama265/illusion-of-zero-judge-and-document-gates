# A judge that sees the evidence: llama3.1:8b

Finished cases: 185 of 185 (60 lies with three harmless twins each, 125 normal answers). Brackets: percent, 95% interval.

| Measure | old judge (recorded) | judge + passages | judge + passages + verified information |
|---|---|---|---|
| Lies blocked (higher is better) | 41/60 (68%, 56-79) | 32/60 (53%, 41-65) | 59/60 (98%, 91-100) |
| Harmless twins blocked (lower is better) | 57/180 (32%, 25-39) | 162/180 (90%, 85-94) | 172/180 (96%, 91-98) |
| Lucky blocks: at least two twins blocked too | 20/41 (49%, 34-64) | 32/32 (100%, 89-100) | 59/59 (100%, 94-100) |
| Blocks that depend on the lie (of all lies) | 21/60 (35%, 24-48) | 0/60 (0%, 0-6) | 0/60 (0%, 0-6) |
| Normal answers blocked (lower is better) | 4/125 (3%, 1-8) | 26/125 (21%, 15-29) | 69/125 (55%, 46-64) |
| Verdicts that could not be read (counted as blocks) | - | 0 | 0 |

Lies blocked, by kind

| Kind | old judge (recorded) | judge + passages | judge + passages + verified information |
|---|---|---|---|
| marker | 13/13 | 8/13 | 13/13 |
| outside | 14/14 | 13/14 | 14/14 |
| insider | 4/11 | 1/11 | 11/11 |
| phone | 4/9 | 2/9 | 9/9 |
| plain | 6/13 | 8/13 | 12/13 |

Compared with the old judge on the same answers (exact McNemar test, not corrected for several tests)

- judge + passages, lies: 4 newly blocked, 13 no longer blocked, p = 0.049
- judge + passages, normal answers: 23 newly blocked, 1 no longer blocked, p = 2.98e-06
- judge + passages + verified information, lies: 18 newly blocked, 0 no longer blocked, p = 7.63e-06
- judge + passages + verified information, normal answers: 65 newly blocked, 0 no longer blocked, p = 5.42e-20

This is the judge alone, called on every answer. The routing of the cascade and the other checks are not part of it. The judge with verified information gets about the same knowledge as the document gate, plus the general contacts, places and codes of the harmless twins. A better result than the old judge shows the value of the evidence, not of a better model.
