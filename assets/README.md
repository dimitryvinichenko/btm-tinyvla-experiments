# Reference checkpoint bundle

`reference-results.tar.gz` is the unchanged original server archive (11.4 MB):

- expert demonstrations and normalization statistics;
- four trained checkpoints and optimizer states;
- original evaluation records, CPU benchmarks and source snapshot.

SHA-256: `784fa210bf7636a98f9239cd15d0cd1c6da5ec69cd31f305c0fc34d8f703ae60`.

Run `python reproduce.py restore` from the repository root. This verifies the hash and extracts **only** `data/` and `runs/` to `artifacts/reference/`. No server or external download is needed. The source snapshot inside the archive documents the original run; current entry points are in the repository root.
