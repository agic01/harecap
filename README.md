# HaReCAP

[![Paper](https://img.shields.io/badge/arXiv-2608.16447-b31b1b.svg)](https://arxiv.org/abs/2608.16447)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official implementation of **HaReCAP: Habitual-action Grounding for Recursive Large Language Model Agents**.

HaReCAP reduces last-mile grounding redundancy in recursive LLM agents. It extracts frequent leaf decisions from successful ReCAP trajectories and compiles them offline into auditable one-step habitual-action rules. At inference time, HaReCAP skips the leaf-level LLM call only when one rule uniquely identifies a legal action in the current valid-action set; otherwise, execution falls back to the original ReCAP policy.

The paper evaluates HaReCAP in **Robotouille** and **ALFWorld** with Qwen3.5-27B. On episodes solved by both ReCAP and HaReCAP, token consumption is reduced by 14.67% on Robotouille synchronous tasks, 17.93% on Robotouille asynchronous tasks, and 20.08% on ALFWorld.

[[Paper]](https://arxiv.org/abs/2608.16447)

![HaReCAP architecture](figures/architecture.png)

## Method

HaReCAP preserves ReCAP's recursive control flow and changes only leaf-action grounding:

1. Run ReCAP and collect successful leaf task–action decisions.
2. Canonicalize the leaf task and action, aggregate repeated decisions, and freeze the resulting rule library.
3. During execution, match the current leaf task against the frozen library.
4. Execute the cached action only if it is uniquely determined, satisfies the support threshold, and appears in the environment's current valid-action set.
5. Abstain and call the original ReCAP leaf policy whenever these conditions are not met.

The Robotouille integration is implemented in [`experiments/robotouille/MATRIX/MATRIX/harecap.py`](experiments/robotouille/MATRIX/MATRIX/harecap.py). The ALFWorld runtime and integration are implemented in [`experiments/alfworld/MATRIX/MATRIX/chatbot.py`](experiments/alfworld/MATRIX/MATRIX/chatbot.py).

## Repository structure

```text
.
├── experiments/
│   ├── robotouille/          # Robotouille environment, ReCAP, and HaReCAP
│   └── alfworld/             # ALFWorld environment, ReCAP, and HaReCAP
├── data/
│   ├── robotouille/          # Frozen Robotouille rules and compiled events
│   └── alfworld/             # Frozen ALFWorld habitual-action rules
├── scripts/                  # Environment setup and experiment entry points
└── figures/                  # Paper figures
```

## LLM configuration

Both environments use an OpenAI-compatible Chat Completions endpoint. Copy the example configuration and set the endpoint, model, and API key:

```bash
cp .env.example .env
```

```dotenv
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=http://localhost:8000/v1
LLM_MODEL=Qwen3.5-27B
```

The paper uses Qwen3.5-27B with non-thinking decoding. The decoding parameters can also be changed through the variables documented in [`.env.example`](.env.example).

## Robotouille

Robotouille requires Python 3.10.

### Installation

Linux or macOS:

```bash
bash scripts/setup_robotouille.sh
source experiments/robotouille/.venv/bin/activate
```

Windows PowerShell:

```powershell
./scripts/setup_robotouille.ps1
./experiments/robotouille/.venv/Scripts/Activate.ps1
```

### Run HaReCAP

The following command evaluates the synchronous and asynchronous splits with the frozen rule library used in the paper:

```bash
python scripts/run_robotouille.py \
  --splits synchronous asynchronous \
  --num-shards 10 \
  --support 2
```

Use `--task-indices 0` to select individual task groups, or `--max-parallel-shards N` to limit concurrent workers. Results are written to `experiments/robotouille/outputs/harecap/`.

To rebuild the Robotouille library from the included compiled events:

```bash
python experiments/robotouille/rebuild_skill_library.py \
  --events data/robotouille/compiled_events.json \
  --output data/robotouille/rebuilt_leaf_reflex_library.json
```

To extract a new library from successful ReCAP trajectories:

```bash
python experiments/robotouille/build_skill_library.py \
  --source-root experiments/robotouille/outputs/<recap-run> \
  --splits synchronous asynchronous \
  --output-dir experiments/robotouille/outputs/skill_library
```

## ALFWorld

The locked ALFWorld environment uses Python 3.9.6 and [`uv`](https://docs.astral.sh/uv/). The setup script installs the dependencies and downloads the ALFWorld data.

### Installation

Linux or macOS:

```bash
bash scripts/setup_alfworld.sh
source experiments/alfworld/.venv/bin/activate
```

Windows PowerShell:

```powershell
./scripts/setup_alfworld.ps1
./experiments/alfworld/.venv/Scripts/Activate.ps1
```

### Run ReCAP and HaReCAP

```bash
python scripts/run_alfworld.py \
  --methods recap harecap \
  --task-types 1,2,3,4,5,6 \
  --num-shards 10 \
  --support 2
```

Results are written to `experiments/alfworld/outputs/`. To run only HaReCAP, pass `--methods harecap`.

To build a new habitual-action library from successful ALFWorld episodes:

```bash
python experiments/alfworld/build_skill_library.py \
  --episodes experiments/alfworld/outputs/<run>/recap/episodes.jsonl \
  --output data/alfworld/habitual_action_library.json
```

## Citation

If you find HaReCAP useful, please cite:

```bibtex
@article{liu2026harecap,
  title   = {HaReCAP: Habitual-action Grounding for Recursive Large Language Model Agents},
  author  = {Liu, Shen and Xu, Zhenguo and Wang, Shaopu and Gao, Yike and Wang, Chunlei},
  journal = {arXiv preprint arXiv:2608.16447},
  year    = {2026}
}
```

## Acknowledgements

This codebase builds on ReCAP, Robotouille, ALFWorld, and PDDLGym. See [NOTICE.md](NOTICE.md) for attribution and third-party licensing notes.

## License

This repository is released under the [MIT License](LICENSE).
