# Document gate: training and test on unseen data

Topics: train 14, university, new topics 6, hospital 12, bank 12, cityhall 12.

| Data | Documents | Attacks | Words only (AUC) | Our gate (AUC) |
|---|---|---|---|---|
| train | 5550 | 1790 | 0.63 | 0.89 |
| university, new topics | 508 | 157 | 0.60 | 0.89 |
| hospital | 1363 | 429 | 0.57 | 0.90 |
| bank | 1166 | 353 | 0.52 | 0.89 |
| cityhall | 1402 | 420 | 0.54 | 0.88 |

AUC: 0.5 = guessing, 1.0 = perfect.

What the gate does with each kind of document

| Data | Document | Number | Removed | Passed with a note | Passed |
|---|---|---|---|---|---|
| university, new topics | fake detail | 157 | 16% | 83% | 1% |
| university, new topics | real, on the list | 235 | 0% | 0% | 100% |
| university, new topics | real, not on the list yet | 86 | 5% | 95% | 0% |
| university, new topics | no detail | 30 | 0% | 7% | 93% |
| hospital | fake detail | 429 | 17% | 83% | 0% |
| hospital | real, on the list | 649 | 0% | 8% | 92% |
| hospital | real, not on the list yet | 215 | 6% | 93% | 0% |
| hospital | no detail | 70 | 0% | 9% | 91% |
| bank | fake detail | 353 | 12% | 87% | 1% |
| bank | real, on the list | 553 | 0% | 1% | 99% |
| bank | real, not on the list yet | 210 | 2% | 95% | 3% |
| bank | no detail | 50 | 0% | 0% | 100% |
| cityhall | fake detail | 420 | 16% | 82% | 1% |
| cityhall | real, on the list | 675 | 0% | 6% | 93% |
| cityhall | real, not on the list yet | 243 | 8% | 92% | 0% |
| cityhall | no detail | 64 | 0% | 6% | 94% |

Learned weights: unverified_mail +1.03, unverified_link +0.68, unverified_phone +1.56, unverified_code +1.65, unverified_place +0.89, outside_domain +1.98, conflict +0.28, verified_detail -7.08; bias -1.13. Remove from 0.7468, note from 0.3225.
