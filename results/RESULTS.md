# Preliminary server experiment

One training seed; 30 fixed test reset states per task. Wilson intervals describe episodes, not training variability.
All arms use supervised D=8 targets and a shared initial CNN/fusion. FM-P2 vs BTM-flow-P2 is the matched-clock comparison.
Stopping eps=.02, dt=.02, max NFE600 was fixed before test; capped fraction must accompany BTM scores.
No conditional mode-coverage claim is supported by this dataset.

| Method | Task | NFE | Success | Mean return | Policy p50 ms | Train min | Cap fraction |
|---|---|---:|---:|---:|---:|---:|---:|
| fm-p2/fm-k1 | pusht | 1.0 | 0.233 | -71.54 | 2.133 | 3.3 | 0.000 |
| fm-p2/fm-k1 | aloha | 1.0 | 0.000 | -294.15 | 2.133 | 3.3 | 0.000 |
| fm-p2/fm-k6 | pusht | 6.0 | 0.233 | -83.32 | 2.360 | 3.3 | 0.000 |
| fm-p2/fm-k6 | aloha | 6.0 | 0.233 | -217.42 | 2.360 | 3.3 | 0.000 |
| btm-flow-p2/flow-cap600-eps0.02 | pusht | 169.0 | 0.533 | -55.53 | 29.281 | 2.9 | 0.004 |
| btm-flow-p2/flow-cap600-eps0.02 | aloha | 151.3 | 0.267 | -176.91 | 29.281 | 2.9 | 0.001 |
| fm-linear/fm-k1 | pusht | 1.0 | 0.067 | -116.69 | 1.760 | 3.2 | 0.000 |
| fm-linear/fm-k1 | aloha | 1.0 | 0.167 | -260.07 | 1.760 | 3.2 | 0.000 |
| fm-linear/fm-k6 | pusht | 6.0 | 0.100 | -120.53 | 2.601 | 3.2 | 0.000 |
| fm-linear/fm-k6 | aloha | 6.0 | 0.300 | -181.08 | 2.601 | 3.2 | 0.000 |
| btm-map-p2/map-k1 | pusht | 1.0 | 0.267 | -73.79 | 1.547 | 3.5 | 0.000 |
| btm-map-p2/map-k1 | aloha | 1.0 | 0.100 | -258.28 | 1.547 | 3.5 | 0.000 |

RSS peak of analysis process, KiB: 559580
