# HaReCAP 方法说明

## 1. 问题

ReCAP 用递归任务树组织长时序推理：当前节点生成有序子任务，只执行第一个子任务；原子动作执行后把最新观测回写父节点，再修正剩余计划。该机制能控制上下文并支持失败恢复，但会在叶子节点产生重复开销。

当叶子任务已经接近动作模板时，例如 `pick up onion1 from board1`，原始 ReCAP 仍需携带父任务、历史、观测和合法动作集合调用一次 LLM，重新生成 exact-match 的合法动作字符串。HaReCAP 把这一部分定义为“最后一跳落地冗余”。

## 2. 核心思路

HaReCAP 从成功 ReCAP 轨迹中抽取一对一的叶子决策：

```text
(leaf task, executed valid action)
```

离线阶段对任务与动作进行规范化，按规范键聚合 support，并冻结为规则库。在线阶段只在叶子 LLM 调用前查询规则库。

```text
ReCAP recursive planner
        │
        ├── composite node ──> recurse as normal
        │
        └── leaf-like node
                │
                ├── unique frozen rule hit ──> execute cached valid action
                └── miss / ambiguity ────────> original ReCAP leaf LLM
```

## 3. Robotouille 触发条件

Robotouille 运行时位于 `MATRIX/MATRIX/chatbot_recap_skill.py`。执行一条反射必须同时满足：

1. 当前任务包含显式对象编号，且能规范化为非空 task key；
2. 冻结规则的 canonical task 与当前 task key 完全相同；
3. 规则 `support >= skill_min_execute_support`；
4. 规则置信度达到阈值；
5. 任务中的所有对象编号都出现在候选合法动作中；
6. 当前合法动作集合中恰好只有一个动作匹配 canonical action。

任一条件失败即返回 `None`，由原 ReCAP 生成动作。动作字符串不做 repair 或近似修正。

## 4. ALFWorld 触发条件

ALFWorld 运行时位于 `alfworld-recap/MATRIX/MATRIX/chatbot.py` 的 `HabitualActionRuntime`。动作文本经过小写、空白折叠和数字 ID 抽象后：

1. 当前叶子任务的规范键在冻结库中达到最小 support；
2. 合法动作集合中规范键相同的动作数量必须等于 1。

否则拒绝触发并继续调用 ReCAP。

## 5. 轨迹与因果边界

冻结库只由成功 ReCAP 轨迹构建，实验期间不更新。HaReCAP 仍保留：

- 父任务与子任务结构；
- 最新 observation 回写；
- 子任务完成后的回溯修正；
- 失败、解析错误和 API 错误记录；
- 原始环境完成信号。

因此论文中的可靠结论是：HaReCAP 能减少重复叶子落地的 LLM 调用与 token；它不主张普遍提升所有任务的成功率。

