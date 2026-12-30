# RESISC45: is there room for 16 numbers to help?

| Head | Width | Validation accuracy (%) | Seeds | Best setting |
|---|---|---|---|---|
| Classical dense layer | 8 | 68.60 | 68.57, 68.75, 68.48 | lr 0.1, unit |
| Classical block, same size | 8 | 68.63 | 68.84, 68.76, 68.29 | lr 0.1, half |
| Nothing | 8 | 68.75 | 68.90, 69.08, 68.27 | lr 0.1, half |
| Classical dense layer | 16 | 76.15 | 76.11, 76.48, 75.86 | lr 0.1, half |
| Classical block, same size | 16 | 76.44 | 76.84, 76.29, 76.19 | lr 0.1, half |
| Nothing | 16 | 76.83 | 76.70, 76.98, 76.81 | lr 0.1, half |
| Linear layer on all features | 256 | 79.45 | 79.57, 79.43, 79.35 | lr 0.003 |

- Linear layer on all features minus the best 8-wide head: **+10.70 points** (needed: 2). **There is room.**
- Best 16-wide head minus the best 8-wide head: +8.08 points.
