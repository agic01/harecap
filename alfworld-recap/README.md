# ALFWorld adapter

This directory contains the ALFWorld-specific ReCAP and HaReCAP runtime. Use the repository-level setup and reproduction entry points:

```bash
bash scripts/setup_alfworld.sh
source alfworld-recap/.venv/bin/activate
python scripts/run_alfworld_smoke.py
python scripts/reproduce_alfworld.py --methods recap harecap --support 2
```

The ALFWorld dataset, virtual environment, logs, and outputs are intentionally excluded from version control. See `../docs/REPRODUCIBILITY.md` for the complete protocol.
