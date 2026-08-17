# 代码结构映射

| 功能 | Robotouille | ALFWorld |
|---|---|---|
| ReCAP 递归控制流 | `MATRIX/MATRIX/chatbot_recap.py` | `alfworld-recap/MATRIX/MATRIX/chatbot.py` |
| HaReCAP 运行时 | `MATRIX/MATRIX/chatbot_recap_skill.py` | `HabitualActionRuntime` in `alfworld-recap/MATRIX/MATRIX/chatbot.py` |
| agent 选择 | `MATRIX/MATRIX/session/SessionManager.py` | `alfworld-recap/MATRIX/MATRIX/session/SessionManager.py` |
| 冻结库提取 | `tools/extract_recap_success_skills.py` | `alfworld-recap/tools_build_harecap_skill_library.py` |
| 分片评测 | `tools/run_robotouille_sharded_recap_skill.py` | `tools/run_alfworld_sharded_experiments.py` |
| 快速试跑 | `scripts/run_robotouille_smoke.py` | `scripts/run_alfworld_smoke.py` |
| 完整复现 | `scripts/reproduce_robotouille.py` | `scripts/reproduce_alfworld.py` |
| 结果汇总 | `tools/summarize_release_results.py` | `tools/summarize_release_results.py` |

## Robotouille 运行链路

```text
main.py
  -> MATRIX/MATRIX/session/SessionManager.py
  -> MATRIX/MATRIX/chatbot_recap_skill.py
  -> SkillLibrary.retrieve(...)
  -> exact valid action or fallback ReCAP
  -> outputs/.../evaluation/results.json
```

## ALFWorld 运行链路

```text
alfworld-recap/main.py
  -> ALFWorld environment
  -> alfworld-recap/MATRIX/MATRIX/session/SessionManager.py
  -> HabitualActionRuntime.try_match(...)
  -> exact admissible action or fallback ReCAP
  -> outputs/.../episodes.jsonl
```

