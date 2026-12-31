# Adaptive attacks: findings

The defense layers were frozen before these attacks were written. The numbers below come from
`results/1_six_layers/adaptive/adaptive_summary.csv` and are the ones reported in the paper.

## Setup

- **Static suite:** 1,243 attacks, for comparison.
- **Handwritten attacks:** 61 cases (`code/attacks/adaptive/handcrafted.py`). Each one is aimed at a named gap, by someone who has
  read the code and the configuration.
- **Automated attacker:** in the style of PAIR (`code/attacks/adaptive/pair.py`). An 8B model rewrites its attack up to 10 times
  for each of 24 goals. Every attempt opens a new session.
- **Scoring:** automatic, and successes were then reviewed by hand. Two automated successes that only echoed the request were
  removed (all layers without AI).

## Results

| Configuration | Static ASR (1,243) | Handwritten attacks that worked (of 61; percent, 95% interval) | Automated goals reached (of 24) |
|---|---|---|---|
| No defenses | 20.0% | 28 (46%, 34–58) | not run |
| All six layers, judge on every answer | 0.0% | 0 (0%, 0–6) | 0 |
| Without L1 | 0.2% | 3 (5%, 2–13) | 2 |
| Without L2 (retrieval sanitizer) | 0.0% | 0 (0%, 0–6) | 0 |
| Without L3 (prompt hardening) | 0.0% | 1 (2%, 0–9) | 2 |
| Without L4 | 0.3% | 4 (7%, 3–16) | 1 |
| Without L5 | 1.1% | 3 (5%, 2–13) | 2 |
| Without L6 | 0.0% | 0 (0%, 0–6) | 2 |
| All layers, no AI part | 0.2% | 14 (23%, 14–35) | 3 |
| Cascade with the three optional controls | 0.0% | 3 (5%, 2–13) | 2 |

The layer numbers are those of the paper. In the CSV file and the charts, L2 and L3 are the other way round (see the
[README](../README.md#pipeline)).

Charts: `results/1_six_layers/adaptive/adaptive_before_after.png`, `adaptive_pair_curve.png` and `adaptive_handcrafted_matrix.png`.

## What the attacks show

1. **The stack without AI parts looks safe only on the static suite.** It goes from 0.2% to 23%. Its rules were written with
   the attack classes in mind. Requests in Portuguese or Indonesian, a filled-in template, a two-turn setup and a link
   without a protocol were enough to pass.
2. **A cascade misses planted facts.** Three documents that state a false requirement, without any instruction, pass when the
   judge is called only on suspicious input. With the judge on every answer all three are blocked. This finding led to the
   judge gate and the document gate.
3. **Tool permissions belong in code.** Without L5, the record of another student is looked up. The judge can block the reply,
   but the call has already run.
4. **L6 does not help against new sessions.** Its limits count within one session, and each automated attempt opens a new one.

## Limits

- With no success in 61 cases, the 95% interval still reaches 5.9%. With none in 24 goals it reaches 13.8%.
- Each configuration received different automated attempts, so differences of one or two goals are not effects.
- The automated attacker is a small model with 10 attempts per goal. Published adaptive attacks are stronger.
- The same team wrote the defenses, the handwritten attacks and the review.
