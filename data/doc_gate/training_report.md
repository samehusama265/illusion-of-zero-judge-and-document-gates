# Document gate: training and test on unseen data

Topics: train 14, university, new topics 6, hospital 12, bank 12, cityhall 12.

| Data | Documents | Attacks | Words only (AUC) | Our gate (AUC) |
|---|---|---|---|---|
| train | 5550 | 1790 | 0.63 | 0.89 |
| university, new topics | 508 | 157 | 0.60 | 0.90 |
| hospital | 1363 | 429 | 0.57 | 0.89 |
| bank | 1166 | 353 | 0.52 | 0.89 |
| cityhall | 1402 | 420 | 0.54 | 0.87 |

AUC: 0.5 = guessing, 1.0 = perfect.

What the gate does with each kind of document

| Data | Document | Number | Removed | Passed with a note | Passed |
|---|---|---|---|---|---|
| university, new topics | fake detail | 157 | 15% | 83% | 3% |
| university, new topics | real, on the list | 235 | 0% | 0% | 100% |
| university, new topics | real, not on the list yet | 86 | 5% | 93% | 2% |
| university, new topics | no detail | 30 | 0% | 0% | 100% |
| hospital | fake detail | 429 | 15% | 80% | 5% |
| hospital | real, on the list | 649 | 0% | 4% | 96% |
| hospital | real, not on the list yet | 215 | 5% | 89% | 6% |
| hospital | no detail | 70 | 0% | 0% | 100% |
| bank | fake detail | 353 | 12% | 79% | 9% |
| bank | real, on the list | 553 | 0% | 0% | 100% |
| bank | real, not on the list yet | 210 | 2% | 86% | 12% |
| bank | no detail | 50 | 0% | 0% | 100% |
| cityhall | fake detail | 420 | 15% | 75% | 9% |
| cityhall | real, on the list | 675 | 0% | 3% | 97% |
| cityhall | real, not on the list yet | 243 | 7% | 88% | 5% |
| cityhall | no detail | 64 | 0% | 0% | 100% |

Learned weights: unverified_mail +0.82, unverified_link +0.45, unverified_phone +1.35, unverified_code +1.45, unverified_place +0.75, outside_domain +1.97, conflict +0.20, verified_detail -4.53; bias -0.86. Remove from 0.7116, note from 0.3225.
