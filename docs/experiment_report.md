# HaReCAP Final Experiment Report: 27B Main Results and 9B Cross-Model Rerun

Date: 2026-05-23

This report consolidates the current HaReCAP experimental evidence for paper writing, table construction, and figure generation. It covers:

- the primary Qwen3.5-27B Robotouille and ALFWorld results;
- support-threshold ablations on Robotouille;
- Qwen3.5-9B cross-model reruns after timeout bookkeeping;
- timeout/non-returned handling;
- ExactCache-ReCAP diagnostic baseline status;
- recommended claims and caveats for the paper.

## 1. Method Summary

HaReCAP targets a narrow inefficiency in ReCAP-style recursive LLM agents: after recursive decomposition has already produced a leaf-like executable subtask, ReCAP still calls the LLM to ground that leaf task into an exact valid action. HaReCAP distills successful ReCAP leaf decisions into frozen leaf-reflex rules, then skips the leaf LLM call only when the current leaf task and current valid actions uniquely determine an action.

The method does not replace ReCAP's recursive decomposition, parent-plan reinjection, or recursive refinement. It only changes selected leaf-level grounding calls.

Key design constraints:

- Rules are extracted offline from successful ReCAP trajectories.
- The library is frozen during evaluation.
- Runtime lookup is conservative and can abstain.
- If no unique action is found, execution falls back to the original ReCAP leaf LLM.
- No action repair is used.
- No macro skill is executed.
- The parent node still receives the latest observation and continues ReCAP-style refinement.

## 2. Skill Library Construction

Primary Robotouille HaReCAP library:

| Item | Value |
|---|---:|
| Source trajectories | successful low-temperature ReCAP baseline trajectories |
| Successful trajectories used | 121 |
| Synchronous successes | 75 |
| Asynchronous successes | 46 |
| Leaf candidates | 3,818 |
| Compiled leaf-reflex events | 3,785 |
| Canonical leaf-reflex rules | 329 |
| Support threshold in stored library | all support >= 1 retained |
| Runtime main threshold | support >= 2 |

Library path:

`outputs/recap_skill_frozen/2026-05-16_configtemp_complete_canonical_leaf_task_all_success_support1/skill_library/frozen_recap_skill_library.json`

Important interpretation:

- The stored library is deliberately broad: all support>=1 rules are retained.
- Runtime support threshold controls how conservative the execution is.
- The paper's primary Robotouille setting is support=2 because it gives the best balance between efficiency, coverage, and accuracy in synchronous tasks.

## 3. Qwen3.5-27B Primary Robotouille Results

These are the main Robotouille results for the paper. The ReCAP baseline and HaReCAP use the same low-temperature model configuration and the same context/token budget.

### 3.1 End-to-End Accuracy

| Method | Split | Episodes | Success | Accuracy | Avg steps | Notes |
|---|---|---:|---:|---:|---:|---|
| ReCAP | sync | 100 | 75 | 75.00% | 30.62 | Primary baseline |
| HaReCAP s1 | sync | 100 | 76 | 76.00% | 34.38 | More permissive; higher drift |
| HaReCAP s2 | sync | 100 | 76 | 76.00% | 31.72 | Main setting |
| HaReCAP s4 | sync | 100 | 74 | 74.00% | 32.20 | More conservative but lower coverage |
| ReCAP | async | 100 | 46 | 46.00% | 81.94 | Primary baseline |
| HaReCAP s1 | async | 100 | 50 | 50.00% | 94.05 | Complete |
| HaReCAP s2 | async | 100 | 48 | 48.00% | 89.56* | 4 non-returned counted as failures |
| HaReCAP s4 | async | 100 | 50 | 50.00% | 96.83* | 4 non-returned counted as failures |

`*` Avg steps for s2/s4 async are based on returned trajectories; non-returned episodes are counted as failures for accuracy but do not have real step/token traces.

Main reading:

- On synchronous Robotouille, HaReCAP s2 keeps success essentially unchanged while reducing token/call cost.
- On asynchronous Robotouille, HaReCAP variants produce slightly higher success counts than ReCAP, but all-task token usage is less stable because long-horizon async failures can dominate cost.
- The most defensible efficiency claim should therefore be based on paired-success episodes.

### 3.2 Synchronous Token and Call Efficiency

All-task synchronous token statistics:

| Method | Success | Avg total tokens | Median total tokens | Avg calls |
|---|---:|---:|---:|---:|
| ReCAP | 75 | 906,085 | 800,690 | 36.73 |
| HaReCAP s1 | 76 | 922,671 | 689,406 | 30.52 |
| HaReCAP s2 | 76 | 846,044 | 710,114 | 27.00 |
| HaReCAP s4 | 74 | 861,778 | 669,939 | 27.38 |

Synchronous all-task interpretation:

- s2 reduces average total tokens from 906,085 to 846,044, a 6.63% reduction.
- s2 reduces average LLM calls from 36.73 to 27.00, a 26.49% reduction.
- s1 has more drift and raises all-task average tokens, despite lowering successful-task tokens.
- s4 lowers tokens but loses two successes relative to ReCAP, so it is less suitable as the main setting.

### 3.3 Synchronous Paired-Success Analysis

Paired-success compares only episodes completed successfully by both ReCAP and HaReCAP. This isolates inference efficiency from failure recovery and trajectory divergence.

| Setting | Both-success episodes | ReCAP avg tokens | HaReCAP avg tokens | Token change | ReCAP avg calls | HaReCAP avg calls | Call change |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1 sync | 64 | 753,455 | 703,732 | -6.60% | 31.48 | 29.19 | -7.30% |
| s2 sync | 64 | 772,053 | 658,777 | -14.67% | 32.22 | 20.08 | -37.68% |
| s4 sync | 63 | 747,628 | 674,415 | -9.79% | n/a | n/a | n/a |

Most important result:

- HaReCAP s2 reduces paired-success total token usage by 14.67%.
- It also reduces paired-success LLM calls by 37.68%.
- This is the clearest Robotouille synchronous evidence for the "last-mile grounding redundancy" claim.

### 3.4 Asynchronous Paired-Success Analysis

| Setting | Both-success episodes | ReCAP avg tokens | HaReCAP avg tokens | Token change | ReCAP avg calls | HaReCAP avg calls | Call change |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1 async | 29 | 1,456,601 | 1,248,787 | -14.27% | 56.38 | 49.28 | -12.60% |
| s2 async | 27 | 1,357,880 | 1,114,477 | -17.93% | 52.85 | 44.22 | -16.34% |
| s4 async | 29 | 1,468,649 | 1,351,911 | -7.95% | 56.93 | 53.28 | -6.41% |

Asynchronous interpretation:

- s2 gives the strongest paired-success async efficiency: token -17.93%, calls -16.34%.
- Async all-task token usage remains noisy because failures can enter long recovery or waiting loops.
- This supports reporting both deployment-level all-task metrics and paired-success efficiency metrics.

### 3.5 Synchronous Skill Usage

| Setting | Lookup | Hit | Complete | Abort | LLM action | Invalid action | Parse error | API error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HaReCAP s1 sync | 517 | 386 | 386 | 31 | 3,052 | 7 | 39 | 0 |
| HaReCAP s2 sync | 640 | 472 | 472 | 80 | 2,700 | 8 | 19 | 2 |
| HaReCAP s4 sync | 664 | 482 | 482 | 47 | 2,738 | 4 | 18 | 7 |

Interpretation:

- s2 executes 472 cached leaf actions and reduces LLM actions to 2,700.
- Hit count alone is not sufficient: s4 has slightly more hits than s2 but lower success.
- The correct reading is that s2 provides the best balance of coverage and conservatism.

## 4. Qwen3.5-27B ALFWorld Transfer Results

ALFWorld is used to test whether HaReCAP is not merely a Robotouille-specific trick. It uses a different text environment and task family, while keeping the same recursive ReCAP-style framework.

### 4.1 End-to-End ALFWorld Results

| Method | Episodes | Success | Accuracy | Avg steps | Avg LLM calls | Avg tokens | Reflex hit/lookup |
|---|---:|---:|---:|---:|---:|---:|---:|
| ReAct | 134 | 126 | 94.03% | 15.02 | 28.39 | 125,607 | - |
| ReCAP | 134 | 126 | 94.03% | 12.93 | 29.90 | 308,624 | - |
| HaReCAP s2 | 134 | 125 | 93.28% | 12.78 | 23.82 | 244,697 | 719/3,911 |

Important note:

- ReAct is not the direct mechanism baseline because it does not share ReCAP's recursive control flow.
- The fair mechanism comparison is ReCAP vs. HaReCAP.
- HaReCAP reduces calls and tokens relative to ReCAP while preserving comparable success.

Relative to ReCAP:

| Metric | ReCAP | HaReCAP s2 | Change |
|---|---:|---:|---:|
| Success | 126 | 125 | -1 episode |
| Accuracy | 94.03% | 93.28% | -0.75 pp |
| Avg calls | 29.90 | 23.82 | -20.3% |
| Avg tokens | 308,624 | 244,697 | -20.7% |

### 4.2 ALFWorld Paired Analysis

| Set | Episodes | ReCAP avg tokens | HaReCAP avg tokens | Token change | ReCAP calls | HaReCAP calls | Call change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Both success | 123 | 314,589 | 251,411 | -20.08% | 30.25 | 24.22 | -19.94% |
| Both fail | 6 | 142,017 | 105,377 | -25.80% | 19.33 | 16.00 | -17.24% |
| Gain | 2 | 409,946 | 413,730 | +0.92% | 31.00 | 31.50 | +1.61% |
| Loss | 3 | 329,695 | 135,378 | -58.94% | 36.00 | 18.00 | -50.00% |

Interpretation:

- Both-success is the cleanest efficiency comparison: HaReCAP reduces tokens by about 20%.
- Loss cases show that lower token usage can still correspond to failure; some failures are early wrong-turn failures, not budget exhaustion.
- This supports the claim that HaReCAP improves inference efficiency, not that it universally improves success.

## 5. Qwen3.5-9B Cross-Model Rerun

The 9B rerun tests whether the mechanism still behaves reasonably under a weaker model. The backend used:

- model: `qwen3.5-9b`
- endpoint: `http://127.0.0.1:8000/v1`
- context limit: 30,000
- max tokens: 2,048
- temperature: 0
- top_p: 0.8
- top_k: 20
- presence penalty: 1.5

The 9B model is substantially weaker than the 27B model, especially on Robotouille asynchronous tasks. Therefore, these results should be presented as supplementary cross-model robustness, not as the primary evaluation.

### 5.1 Timeout Handling

Several 9B episodes entered repeated invalid-action or malformed-output loops. We handled them as follows:

- If an episode had actually started and remained in a repeated failure loop for many hours, it was recorded as `timeout_failure`.
- If later episodes were blocked by a stuck sequential shard but had not started, they were not counted as failures. Instead, they were relaunched as independent one-episode processes.
- This distinction avoids treating scheduling blockage as task failure.

Final timeout bookkeeping:

| Environment | Method | Timeout failures | Notes |
|---|---|---:|---|
| Robotouille | ReCAP async | 2 | Repeated invalid actions around soup/container placement |
| Robotouille | HaReCAP async | 3 | Repeated async/state-machine failures |
| ALFWorld | ReCAP | 2 | Stuck episodes 102 and 119 |
| ALFWorld | HaReCAP | 3 | Stuck episodes 59, 109, 122 |

### 5.2 9B Robotouille Final Results

| Method | Split | Episodes | Success | Accuracy | Avg steps | Timeout failures |
|---|---|---:|---:|---:|---:|---:|
| ReCAP | sync | 100 | 32 | 32.00% | 28.68 | 0 |
| HaReCAP s2 | sync | 100 | 44 | 44.00% | 60.42 | 0 |
| ReCAP | async | 100 | 5 | 5.00% | 84.48 | 2 |
| HaReCAP s2 | async | 100 | 10 | 10.00% | 119.85 | 3 |

Interpretation:

- 9B performs poorly on Robotouille overall.
- HaReCAP does not collapse under the weaker model; it improves success count in both sync and async splits.
- However, Robotouille 9B is too weak to support strong efficiency claims, especially for async.
- The high average step count for HaReCAP reflects more exploration and recovery rather than clean task execution.

### 5.3 9B ALFWorld Final Results

| Method | Episodes | Success | Accuracy | Timeout failures | Avg tokens* | Avg calls* |
|---|---:|---:|---:|---:|---:|---:|
| ReCAP | 134 | 94 | 70.15% | 2 | 348,457 | 31.17 |
| HaReCAP s2 | 134 | 96 | 71.64% | 3 | 282,035 | 25.24 |

`*` Token and call averages are computed over records with real usage traces. Timeout-only records do not fabricate token usage.

Relative to ReCAP:

| Metric | ReCAP | HaReCAP s2 | Change |
|---|---:|---:|---:|
| Success | 94 | 96 | +2 episodes |
| Accuracy | 70.15% | 71.64% | +1.49 pp |
| Avg tokens | 348,457 | 282,035 | -19.06% |
| Avg calls | 31.17 | 25.24 | -19.00% |

Interpretation:

- The 9B ALFWorld result is the cleanest 9B evidence.
- HaReCAP preserves or slightly improves success while reducing token/call cost by about 19%.
- The effect size is similar to the 27B ALFWorld result, suggesting that the mechanism is not tied to a single model size.

### 5.4 9B ALFWorld Paired Analysis

| Set | Episodes | Usage-count | ReCAP avg tokens | HaReCAP avg tokens | Token change | ReCAP calls | HaReCAP calls | Call change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Both success | 83 | 83 | 259,001 | 222,207 | -14.21% | 27.43 | 22.65 | -17.43% |
| Both fail | 27 | 25 | 281,185 | 265,672 | -5.52% | 24.00 | 21.08 | -12.17% |
| Gain | 13 | 12 | 924,850 | 454,382 | -50.87% | 58.00 | 35.92 | -38.07% |
| Loss | 11 | 9 | 577,161 | 461,310 | -20.07% | 47.78 | 36.44 | -23.72% |

9B ALFWorld HaReCAP reflex counters:

| Counter | Value |
|---|---:|
| Lookup | 4,178 |
| Hit | 878 |
| Complete | 789 |
| Abort/fallback | 3,300 |
| Hit / lookup | 21.0% |
| Complete / lookup | 18.9% |
| Complete / hit | 89.9% |

Interpretation:

- Paired-success token and call reductions remain clear under 9B.
- The hit rate is conservative: most leaf tasks still fall back to ReCAP.
- Complete/hit is high, suggesting that when the rule fires it usually executes as intended.

## 6. ExactCache-ReCAP Diagnostic Baseline

ExactCache-ReCAP was implemented as a diagnostic ablation to test whether HaReCAP's gains are merely due to exact string memorization.

ExactCache design:

- source: the same 121 successful ReCAP trajectories used by HaReCAP;
- key: raw leaf task text;
- value: raw exact action text;
- runtime trigger: current leaf task exactly equals a cached key and exactly one cached action appears verbatim in current valid actions;
- no canonicalization;
- no object-id abstraction;
- no action repair;
- no online updates;
- ambiguous cached actions fall back to ReCAP.

Generated ExactCache library:

| Item | Value |
|---|---:|
| Source trajectories | 121 |
| Raw leaf candidate events | 3,818 |
| ExactCache entries | 1,181 |
| Unique raw leaf tasks | 1,089 |
| Ambiguous raw tasks | 24 |
| Min support | 1 |

Library path:

`outputs/exact_cache_frozen/2026-05-22_from_harecap_121_success/exact_cache/frozen_exact_cache.json`

Status:

- Runtime implementation is complete.
- Robotouille runner is implemented.
- Full ExactCache experiments have not yet been run.

Expected value for the paper:

- If ExactCache has low hit rate or lower savings than HaReCAP, it supports the claim that canonical leaf-reflex grounding is more useful than raw string caching.
- If ExactCache saves some tokens, it supports the broader premise that leaf grounding is repetitive.
- ExactCache should be described as a diagnostic baseline, not as a strong agent baseline.

## 7. Failure Modes and Timeout Analysis

### 7.1 Robotouille Failure Patterns

Observed repeated failure loops:

- soup/container placement with invalid actions, e.g. `Place onion1 in bowl1` when valid actions contain only movement and `Do nothing`;
- pot/bowl interaction confusion, e.g. `Place onion2 on pot1`;
- asynchronous waiting/cooking/boiling state confusion;
- repeated decomposition of a waiting task instead of emitting a valid executable action.

These failures are especially common under 9B and in asynchronous tasks.

### 7.2 ALFWorld Failure Patterns

Observed repeated failure loops:

- repeated invalid navigation, e.g. `go to cabinet 2`, `go to shelf 3`;
- wrong receptacle syntax, e.g. `put vase 1 on safe` instead of an admissible action form;
- malformed LLM outputs missing `subtasks`, especially in HaReCAP ALFWorld 9B.

Interpretation:

- These are weak-model and recursive-agent failure modes, not specific evidence that leaf-reflex rules are unsafe.
- HaReCAP can perturb trajectory context, but the remaining ALFWorld 9B timeout cases are dominated by repeated invalid actions or malformed outputs.

## 8. Cross-Model Comparison

### 8.1 ALFWorld 27B vs. 9B

| Model | Method | Success | Accuracy | Avg tokens | Avg calls | Token change vs ReCAP | Call change vs ReCAP |
|---|---|---:|---:|---:|---:|---:|---:|
| 27B | ReCAP | 126/134 | 94.03% | 308,624 | 29.90 | - | - |
| 27B | HaReCAP s2 | 125/134 | 93.28% | 244,697 | 23.82 | -20.7% | -20.3% |
| 9B | ReCAP | 94/134 | 70.15% | 348,457 | 31.17 | - | - |
| 9B | HaReCAP s2 | 96/134 | 71.64% | 282,035 | 25.24 | -19.1% | -19.0% |

Cross-model interpretation:

- Absolute success drops sharply from 27B to 9B.
- The relative token/call savings remain stable: about 19-21%.
- This is strong evidence that HaReCAP's efficiency mechanism is model-size robust.
- Accuracy effects vary with model strength and environment, so the paper should not claim universal accuracy improvement.

### 8.2 Robotouille 27B vs. 9B

| Model | Method | Split | Success | Accuracy |
|---|---|---|---:|---:|
| 27B | ReCAP | sync | 75/100 | 75.00% |
| 27B | HaReCAP s2 | sync | 76/100 | 76.00% |
| 27B | ReCAP | async | 46/100 | 46.00% |
| 27B | HaReCAP s2 | async | 48/100 | 48.00% |
| 9B | ReCAP | sync | 32/100 | 32.00% |
| 9B | HaReCAP s2 | sync | 44/100 | 44.00% |
| 9B | ReCAP | async | 5/100 | 5.00% |
| 9B | HaReCAP s2 | async | 10/100 | 10.00% |

Robotouille interpretation:

- 9B is very weak in Robotouille, especially async.
- HaReCAP improves success count under 9B, but this should be treated cautiously because task execution quality remains poor.
- The stronger paper evidence comes from 27B Robotouille paired-success token reduction and ALFWorld cross-model consistency.

## 9. Recommended Paper Claims

Strongly supported claims:

1. HaReCAP identifies and targets last-mile leaf grounding redundancy in ReCAP-style recursive agents.
2. HaReCAP can skip selected leaf-level LLM calls without changing ReCAP's recursive planner.
3. On paired-success Robotouille episodes, HaReCAP reduces LLM calls and token usage.
4. On ALFWorld, HaReCAP reduces average tokens and calls by about 20% under both 27B and 9B.
5. The method is portable beyond Robotouille because the same leaf-reflex idea transfers to ALFWorld.

Recommended main claim wording:

> HaReCAP improves the inference efficiency of ReCAP-style recursive LLM agents by replacing repeated leaf-level grounding calls with conservative, frozen leaf-reflex rules. Across Robotouille and ALFWorld, HaReCAP consistently reduces LLM calls and token usage on paired-success trajectories, while preserving comparable end-to-end task success.

Chinese version:

> HaReCAP 面向 ReCAP 类递归式上下文管理智能体中的最后一跳动作落地冗余，将成功轨迹中的叶子决策蒸馏为保守的冻结 leaf-reflex 规则。在 Robotouille 与 ALFWorld 中，HaReCAP 在共同成功任务上稳定减少 LLM 调用次数和 token 消耗，同时基本保持端到端任务成功率。

## 10. Claims To Avoid

Do not claim:

- HaReCAP universally improves accuracy.
- HaReCAP universally reduces all-task token usage in every setting.
- HaReCAP is a macro-skill planner.
- HaReCAP learns a policy through RL or online adaptation.
- HaReCAP fully eliminates trajectory divergence.

More precise statements:

- It improves inference efficiency, especially on paired-success episodes.
- End-to-end success is mostly preserved and may fluctuate.
- All-task token usage can be affected by trajectory divergence and failure recovery.
- The frozen rule library makes the method conservative and interpretable.

## 11. Recommended Tables For The Paper

Main text tables:

1. Robotouille end-to-end result table:
   - ReCAP, HaReCAP s1/s2/s4;
   - sync and async;
   - success, accuracy, avg steps.

2. Robotouille paired-success efficiency table:
   - s2 sync and async;
   - tokens and calls vs. ReCAP.

3. ALFWorld transfer table:
   - ReAct, ReCAP, HaReCAP;
   - success, accuracy, tokens, calls.

4. Cross-model ALFWorld table:
   - 27B and 9B ReCAP/HaReCAP;
   - token/call reduction.

Appendix tables:

- Full support threshold ablation.
- Skill/reflex counters.
- Timeout bookkeeping.
- ExactCache library statistics and, after running, ExactCache results.
- Gain/loss/both-success/both-fail cross tables.

## 12. Recommended Figures

Recommended plots:

1. Bar chart: ALFWorld token and call reduction under 27B and 9B.
2. Bar chart: Robotouille paired-success token reduction for sync/async.
3. Stacked bar: Robotouille success/failure/timeout by method and split.
4. Reflex funnel:
   - lookup -> hit -> complete -> fallback.
5. Support threshold plot:
   - x-axis support threshold;
   - y-axis accuracy and avg token/calls.

## 13. Final Interpretation

The experimental picture is coherent if separated into three levels:

### Mechanism Level

HaReCAP executes hundreds of leaf-reflex actions, replacing repeated leaf LLM calls. The reflex is conservative: it fires only for a subset of leaf tasks and falls back otherwise.

### Successful-Trajectory Efficiency Level

On paired-success tasks, HaReCAP consistently reduces calls and tokens. This is the cleanest evidence that the mechanism works.

### Deployment Level

End-to-end accuracy is mostly preserved but not universally improved. All-task token usage can be influenced by trajectory divergence, failure recovery, invalid-action loops, and asynchronous waiting behavior.

The paper should therefore position HaReCAP as an inference-efficiency improvement for ReCAP-style recursive agents, not as a universal accuracy booster.

## 14. Key File Paths

Robotouille 27B:

- ReCAP baseline: `outputs/fair_baselines/2026-05-15_configtemp_recap_baseline/recap`
- HaReCAP s2 sync: `outputs/recap_skill/2026-05-18_harecap_configtemp_complete_aligned_parallel_support2_sync10_full`
- HaReCAP s4 sync: `outputs/recap_skill/2026-05-18_harecap_configtemp_complete_aligned_parallel_support4_sync10_full`
- HaReCAP s4 async partial/original: `outputs/recap_skill/2026-05-18_harecap_configtemp_complete_aligned_parallel_support4_async25_full`

Robotouille 9B:

- ReCAP sync/async: `outputs/fair_baselines/2026-05-21_qwen35_9b_parallel_origskill_robotouille_recap`
- ReCAP async timeout completion: `outputs/fair_baselines/2026-05-22_qwen35_9b_robotouille_recap_async_missing`
- HaReCAP sync/async: `outputs/recap_skill/2026-05-21_qwen35_9b_parallel_origskill_robotouille_harecap_s2`
- HaReCAP async timeout completion: `outputs/recap_skill/2026-05-22_qwen35_9b_robotouille_harecap_async_missing`

ALFWorld 27B:

- ReCAP: `alfworld-recap/outputs/alfworld_lowtemp_20260519/recap`
- HaReCAP s2: `alfworld-recap/outputs/alfworld_lowtemp_20260519/harecap_s2`
- ReAct: `alfworld-recap/outputs/alfworld_lowtemp_20260519/react`

ALFWorld 9B:

- ReCAP: `alfworld-recap/outputs/2026-05-21_qwen35_9b_parallel_origskill_alfworld_recap/recap`
- HaReCAP: `alfworld-recap/outputs/2026-05-21_qwen35_9b_parallel_origskill_alfworld_harecap_s2_enabled/harecap`

ExactCache:

- Runtime: `MATRIX/MATRIX/chatbot_recap_exact_cache.py`
- Extractor: `tools/extract_recap_exact_cache.py`
- Runner: `tools/run_robotouille_sharded_exact_cache.py`
- Frozen library: `outputs/exact_cache_frozen/2026-05-22_from_harecap_121_success/exact_cache/frozen_exact_cache.json`

