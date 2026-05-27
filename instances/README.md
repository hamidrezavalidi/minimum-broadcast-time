# Benchmark instances

See [`../docs/INSTANCES.md`](../docs/INSTANCES.md) for a
description of each benchmark set.

To (re)generate all instances:

```bash
PYTHONPATH=.. python generate.py --set all
```

Generated files are excluded from version control via the
top-level `.gitignore`; only `benchmark/` is committed.
