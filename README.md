# HaReCAP

HaReCAP（Habitual-action Grounded ReCAP）在 ReCAP 的递归规划流程中加入一个冻结、可拒绝触发的叶子动作反射器。它只替换叶子节点上的最后一次动作落地 LLM 调用；递归分解、父节点回溯和基于新观测的计划修正仍由 ReCAP 完成。

本目录是从研究工程中整理出的独立发布包，可直接作为新的 GitHub 仓库根目录。它包含：

- Robotouille 与 ALFWorld 两套实验代码；
- 论文主实验使用的冻结规则库；
- 单元测试、环境自检、快速试跑与完整复现入口；
- 规则库重建脚本、实验结果汇总工具和参考指标；
- 方法、代码结构与复现实验说明。

![HaReCAP architecture](docs/figures/architecture.png)

## 目录结构

```text
harecap-release/
├── MATRIX/                         # Robotouille ReCAP / HaReCAP agent
├── alfworld-recap/                # ALFWorld ReCAP / HaReCAP agent
├── agents, backend, robotouille/  # Robotouille 环境与 agent 基础代码
├── conf/                           # Hydra 实验配置
├── data/
│   ├── frozen_libraries/           # 论文实验使用的冻结规则库
│   └── reference_metrics.json      # 论文结果核验值
├── scripts/                        # 安装、自检、快速运行与完整复现入口
├── tools/                          # 分片运行、规则提取、结果汇总工具
├── tests/                          # 不调用 LLM 的方法级单元测试
└── docs/                           # 方法、代码图谱和复现说明
```

## 1. 无 API 的方法自检

只需要 Python 3.10+，不安装完整环境也能验证两套运行时的规则加载、唯一匹配、support 门控和拒绝触发逻辑：

```bash
python -m unittest discover -s tests -v
python scripts/verify_release.py
```

## 2. Robotouille 快速运行

建议 Python 3.10，并使用单独虚拟环境：

### Linux / macOS

```bash
bash scripts/setup_robotouille.sh
source .venv-robotouille/bin/activate
cp .env.example .env
```

### Windows PowerShell

```powershell
./scripts/setup_robotouille.ps1
./.venv-robotouille/Scripts/Activate.ps1
Copy-Item .env.example .env
```

在 `.env` 中填写 OpenAI-compatible API 地址、密钥与模型名，然后运行一个同步任务 episode：

```bash
python scripts/run_robotouille_smoke.py
```

只查看将要执行的命令：

```bash
python scripts/run_robotouille_smoke.py --dry-run
```

论文协议的 HaReCAP 全量运行：

```bash
python scripts/reproduce_robotouille.py \
  --splits synchronous asynchronous \
  --num-shards 10 \
  --support 2
```

## 3. ALFWorld 快速运行

ALFWorld 与 Robotouille 的依赖版本不同，请使用独立环境。推荐安装 `uv`：

### Linux / macOS

```bash
bash scripts/setup_alfworld.sh
source alfworld-recap/.venv/bin/activate
```

### Windows PowerShell

```powershell
./scripts/setup_alfworld.ps1
./alfworld-recap/.venv/Scripts/Activate.ps1
```

安装脚本会把数据下载到 `alfworld-recap/alfworld_data/`。随后可运行一个任务：

```bash
python scripts/run_alfworld_smoke.py
```

完整对照实验：

```bash
python scripts/reproduce_alfworld.py \
  --methods recap harecap \
  --num-shards 10 \
  --support 2
```

## 4. 规则库

发布包默认使用：

- Robotouille：`data/frozen_libraries/robotouille/frozen_leaf_reflex_library.json`
- ALFWorld：`data/frozen_libraries/alfworld/frozen_habitual_action_library.json`

运行时规则库保持冻结，不会被在线更新。Robotouille 规则可从随包提供的 3,785 条编译事件确定性重建：

```bash
python tools/rebuild_robotouille_library.py \
  --events data/frozen_libraries/robotouille/compiled_events.json \
  --output outputs/rebuilt_robotouille_library.json \
  --min-support 1
```

从新产生的成功 ReCAP 轨迹重新提取规则，见 [复现实验说明](docs/REPRODUCIBILITY.md)。

## 5. 设计边界

HaReCAP 不做以下操作：

- 不替换中间层规划；
- 不执行多步 macro skill；
- 不修改或模糊匹配环境动作；
- 不在失败或歧义时强制命中；
- 不在线学习或跨实验污染规则库。

只有任务键、对象约束、support 阈值和唯一合法动作同时满足时，叶子反射才执行；否则完整回退到原始 ReCAP 叶子 LLM。

## 6. 文档

- [方法说明](docs/METHOD.md)
- [复现实验说明](docs/REPRODUCIBILITY.md)
- [代码结构映射](docs/CODE_MAP.md)
- [参考结果](docs/RESULTS.md)

## License 与来源

本项目延续原 Robotouille 代码的 MIT License。第三方依赖及 ALFWorld 数据遵循各自许可证；开源前请再核对论文、图片、数据和模型的发布许可。详见 [NOTICE.md](NOTICE.md)。
