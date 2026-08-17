# 复现实验说明

## 1. 环境隔离

Robotouille 与 ALFWorld 使用不同依赖版本，应分别使用 `.venv-robotouille` 和 `alfworld-recap/.venv`。ALFWorld 的锁文件固定 Python 3.9.6。推荐在 Linux 上执行完整实验；Windows 可运行代码和快速测试，但部分图形、TextWorld 或编译型依赖在 Linux 上更稳定。

完整实验需要 OpenAI-compatible Chat Completions 服务。复制 `.env.example` 为 `.env`，填写：

```dotenv
OPENAI_API_KEY=...
OPENAI_BASE_URL=http://host:port/v1
LLM_MODEL=...
```

不要提交 `.env`。

## 2. 无 LLM 的确定性检查

```bash
python -m unittest discover -s tests -v
python scripts/verify_release.py
```

该检查验证：

- Robotouille 冻结库有 329 条规则；
- 编译事件有 3,785 条；
- ALFWorld 冻结库结构有效；
- support=2 时唯一合法动作可以触发；
- support 不足、动作歧义或对象不一致时会拒绝触发；
- 关键配置和实验入口存在。

## 3. Robotouille

快速单 episode：

```bash
python scripts/run_robotouille_smoke.py
```

HaReCAP 全量：

```bash
python scripts/reproduce_robotouille.py \
  --splits synchronous asynchronous \
  --num-shards 10 \
  --max-parallel-shards 10 \
  --support 2 \
  --episode-timeout-seconds 1800
```

只运行 support 消融：

```bash
python scripts/reproduce_robotouille.py --splits synchronous --support 1
python scripts/reproduce_robotouille.py --splits synchronous --support 2
python scripts/reproduce_robotouille.py --splits synchronous --support 4
```

运行原始 ReCAP 基线：

```bash
python tools/run_recap_paper_deepseek.py
```

该入口按论文配置依次执行 synchronous 和 asynchronous。输出保存在 `outputs/recap_deepseek_paper/`。

### 从成功轨迹重建规则库

如果已有一个 ReCAP 输出根目录，并包含同步/异步的成功轨迹、tree、history 与 cost 文件：

```bash
python tools/extract_recap_success_skills.py \
  --source-root outputs/<recap-run-root> \
  --splits synchronous asynchronous \
  --count 0 \
  --min-support 1 \
  --output-dir outputs/my_frozen_library
```

随后将 `outputs/my_frozen_library/skill_library/frozen_recap_skill_library.json` 传给 HaReCAP runner 的 `--skill-library-path`。

若只需验证随包规则库的编译过程，可从 `compiled_events.json` 重建：

```bash
python tools/rebuild_robotouille_library.py \
  --events data/frozen_libraries/robotouille/compiled_events.json \
  --output outputs/rebuilt_robotouille_library.json
```

## 4. ALFWorld

安装依赖并下载数据后，快速单任务：

```bash
python scripts/run_alfworld_smoke.py
```

完整 ReCAP / HaReCAP 对照：

```bash
python scripts/reproduce_alfworld.py \
  --methods recap harecap \
  --task-types 1,2,3,4,5,6 \
  --num-shards 10 \
  --max-parallel-shards 10 \
  --support 2 \
  --episode-timeout-seconds 1800
```

ALFWorld runner 会自动使用发布包中的冻结库。也可通过 `--skill-library-path` 覆盖。

## 5. 汇总

Robotouille：

```bash
python tools/summarize_release_results.py \
  outputs/<run>/recap_skill/synchronous/evaluation/results.json
```

ALFWorld：

```bash
python tools/summarize_release_results.py \
  alfworld-recap/outputs/<run>/recap/episodes.jsonl \
  alfworld-recap/outputs/<run>/harecap/episodes.jsonl
```

## 6. 必须记录的元数据

每次正式实验至少记录：

- Git commit；
- 模型名、服务端版本和权重来源；
- API base URL 的主机部分，不记录密钥；
- decoding 参数与 context/token 限制；
- 冻结规则库路径、SHA256 和 support 阈值；
- 数据 split、任务类型、seed、分片数和超时；
- 成功率、LLM calls、prompt/completion/total tokens；
- paired-success 统计。
