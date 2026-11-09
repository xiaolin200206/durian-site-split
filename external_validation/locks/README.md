# Locks

One `lock.json` per compute machine, each committed before any test set of its dataset was scored.
The commit that adds a file is its public timestamp.

| File | Dataset | Machine |
|---|---|---|
| `cct_lock.json` | CCT-20 | NVIDIA RTX 4080 SUPER 32 GB (RiverMind cloud) |
| `rdd_lock.json` | RDD2022 | NVIDIA RTX 3080 Ti 12 GB (AutoDL) |

Both must carry the same `protocol_sha256`, and it must equal the last line of `python lock.py protocol`
run in `external_validation/`. `root_sha256` differs between machines because it also covers each machine's
data, labels and fold manifests (with their paths).
