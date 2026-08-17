# 参考结果

本页只用于核对实验管线是否与论文版本一致。完整统计来源保存在 `experiment_report.md`、`raw_statistics.md` 和 `data/reference_metrics.json`。

## Robotouille synchronous，100 episodes

| 方法 | 成功率 | 平均 LLM calls | 总 tokens |
|---|---:|---:|---:|
| ReCAP | 75.0% | 36.73 | 906,085 |
| HaReCAP support=1 | 76.0% | 30.52 | 922,671 |
| HaReCAP support=2 | 76.0% | 27.00 | 846,044 |
| HaReCAP support=4 | 74.0% | 27.38 | 861,778 |

support=2 的 all-task token 相对 ReCAP 下降 6.63%。

## Paired-success

| 环境 | 共同成功数 | token 变化 | LLM calls 变化 |
|---|---:|---:|---:|
| Robotouille synchronous | 64 | -14.67% | -37.68% |
| Robotouille asynchronous | 27 | -17.93% | -16.34% |
| ALFWorld | 123 | -20.08% | -19.94% |

## ALFWorld all-task

| 方法 | 成功 | 成功率 | 平均 LLM calls | 平均 tokens |
|---|---:|---:|---:|---:|
| ReCAP | 126/134 | 94.03% | 29.90 | 308,624 |
| HaReCAP support=2 | 125/134 | 93.28% | 23.82 | 244,697 |

由于 LLM 服务、模型权重、推理引擎和采样实现可能不同，重新运行不应期待逐 token 完全一致。应首先核对协议、成功率量级、调用次数以及 paired-success 方向。

