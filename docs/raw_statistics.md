# HaReCAP Raw Experiment Statistics (2026-06-11)

This file was regenerated directly from the raw experiment outputs, not from prior summary notes. Robotouille statistics are read from `*.summary.json`; ALFWorld statistics are recomputed from `episodes.jsonl`.

## Notes on Units

- `Avg. Tok.` and `Avg. Calls` are per-task averages.
- `Lookup`, `Hit`, `Complete`, and `Abort` are raw HaReCAP runtime counters.
- `Complete/Lookup` is the directly useful skip rate: leaf LLM calls replaced by local leaf-reflex execution divided by lookup opportunities.
- Some Robotouille async support=2 and Qwen3.5-9B Robotouille runs are split across partial/resume raw directories without a single top-level summary; they are listed under missing/partial-data notes rather than silently merged.

## All-Task Summary: Robotouille

| Experiment | Tasks | Success | Acc. | Avg. Steps | Avg. Tok. | Avg. Calls | Lookup | Hit | Complete | Abort | Complete/Lookup | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Robotouille Sync / ReCAP / Qwen3.5-27B | 100 | 82 | 82.00% | 31.35 | 922,948.32 | 36.13 | 0 | 0 | 0 | 0 | -- | `outputs/recap_deepseek_paper/2026-05-04_recap_same_budget_qwen3_5_27b/synchronous.summary.json` |
| Robotouille Async / ReCAP / Qwen3.5-27B | 100 | 47 | 47.00% | 65.47 | 2,227,769.67 | 81.32 | 0 | 0 | 0 | 0 | -- | `outputs/recap_deepseek_paper/2026-05-04_recap_same_budget_qwen3_5_27b/asynchronous.summary.json` |
| Robotouille Sync / HaReCAP s=1 / Qwen3.5-27B | 100 | 76 | 76.00% | 34.38 | 922,671.26 | 37.01 | 517 | 386 | 386 | 31 | 74.66% | `outputs/recap_skill/2026-05-16_harecap_configtemp_complete_aligned_support1_sync10_full/synchronous.summary.json` |
| Robotouille Sync / HaReCAP s=2 / Qwen3.5-27B | 100 | 76 | 76.00% | 31.72 | 869,665.11 | 35.44 | 640 | 472 | 472 | 80 | 73.75% | `outputs/recap_skill/2026-05-18_harecap_configtemp_complete_aligned_parallel_support2_sync10_full/synchronous.summary.json` |
| Robotouille Sync / HaReCAP s=4 / Qwen3.5-27B | 100 | 74 | 74.00% | 32.20 | 861,777.96 | 34.97 | 664 | 482 | 482 | 47 | 72.59% | `outputs/recap_skill/2026-05-18_harecap_configtemp_complete_aligned_parallel_support4_sync10_full/synchronous.summary.json` |
| Robotouille Async / HaReCAP s=1 / Qwen3.5-27B | 100 | 46 | 46.00% | 93.14 | 2,890,316.24 | 108.63 | 1,817 | 1,047 | 1,047 | 510 | 57.62% | `outputs/recap_skill/2026-05-14_harecap_compact_support1_async25_full/asynchronous.summary.json` |
| Robotouille Async / HaReCAP s=4 / Qwen3.5-27B | 95 | 49 | 51.58% | 95.79 | 3,259,028.24 | 122.60 | 1,342 | 421 | 421 | 209 | 31.37% | `outputs/recap_skill/2026-05-18_harecap_configtemp_complete_aligned_parallel_support4_async25_full/asynchronous.summary.json` |
| Robotouille Sync / HaReCAP s=2 / Gemma4-26B | 100 | 55 | 55.00% | 77.57 | 2,541,542.44 | 95.94 | 4,088 | 2,691 | 2,691 | 1,868 | 65.83% | `outputs/recap_skill/2026-05-23_gemma4_26b_robotouille_harecap_s2/synchronous.summary.json` |
| Robotouille Async / HaReCAP s=2 / Gemma4-26B | 100 | 24 | 24.00% | 146.80 | 3,725,517.96 | 141.57 | 3,047 | 1,798 | 1,798 | 1,084 | 59.01% | `outputs/recap_skill/2026-05-23_gemma4_26b_robotouille_harecap_s2/asynchronous.summary.json` |

## All-Task Summary: ALFWorld

| Experiment | Tasks | Success | Acc. | Avg. Steps | Avg. Tok. | Avg. Calls | Lookup | Hit | Complete | Abort | Complete/Lookup | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ALFWorld / ReCAP / Qwen3.5-27B | 134 | 126 | 94.03% | 12.93 | 308,623.52 | 29.90 | 0 | 0 | 0 | 0 | -- | `alfworld-recap/outputs/alfworld_lowtemp_20260519/recap/episodes.jsonl` |
| ALFWorld / HaReCAP s=2 / Qwen3.5-27B | 134 | 125 | 93.28% | 12.78 | 244,697.04 | 23.82 | 3,911 | 719 | 612 | 3,192 | 15.65% | `alfworld-recap/outputs/alfworld_lowtemp_20260519/harecap_s2/episodes.jsonl` |
| ALFWorld / ReCAP / Qwen3.5-9B | 134 | 94 | 70.15% | 14.93 | 343,256.06 | 30.70 | 0 | 0 | 0 | 0 | -- | `alfworld-recap/outputs/2026-05-21_qwen35_9b_parallel_origskill_alfworld_recap/recap/episodes.jsonl` |
| ALFWorld / HaReCAP s=2 / Qwen3.5-9B | 134 | 96 | 71.64% | 15.61 | 275,720.43 | 24.68 | 4,178 | 878 | 789 | 3,300 | 18.88% | `alfworld-recap/outputs/2026-05-21_qwen35_9b_parallel_origskill_alfworld_harecap_s2_enabled/harecap/episodes.jsonl` |
| ALFWorld / ReCAP / Gemma4-26B | 134 | 89 | 66.42% | 16.72 | 501,186.32 | 43.84 | 0 | 0 | 0 | 0 | -- | `alfworld-recap/outputs/2026-05-23_gemma4_26b_alfworld_recap/recap/episodes.jsonl` |
| ALFWorld / HaReCAP s=2 / Gemma4-26B | 134 | 101 | 75.37% | 18.21 | 443,884.70 | 36.82 | 6,086 | 1,182 | 1,052 | 4,904 | 17.29% | `alfworld-recap/outputs/2026-05-30_gemma4_26b_alfworld_harecap_s2_incremental_50shards/harecap/episodes.jsonl` |

## Both-Success Summary: ALFWorld

| Experiment | Both-Success Tasks | ReCAP Avg. Tok. | HaReCAP Avg. Tok. | Tok. Delta | ReCAP Avg. Calls | HaReCAP Avg. Calls | Call Delta | Lookup | Hit | Complete | Abort | Complete/Lookup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALFWorld / Qwen3.5-27B / both-success | 123 | 314,589.20 | 251,410.98 | -20.08% | 30.25 | 24.22 | -19.94% | 3,660 | 681 | 576 | 2,979 | 15.74% |
| ALFWorld / Qwen3.5-9B / both-success | 83 | 259,001.47 | 222,206.51 | -14.21% | 27.43 | 22.65 | -17.44% | 2,420 | 547 | 470 | 1,873 | 19.42% |
| ALFWorld / Gemma4-26B / both-success | 82 | 282,698.18 | 223,068.76 | -21.09% | 30.15 | 24.09 | -20.11% | 2,524 | 575 | 471 | 1,949 | 18.66% |

## Trigger-Statistics Candidates for the Paper

A compact mechanism-evidence table can use the following rows. These are all from raw counters and use the default support threshold `s=2` where available.

| Setting | Scope | Tasks | Lookup | Hit | Complete | Abort | Complete/Lookup | Comment |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Robotouille Sync / HaReCAP s=2 / Qwen3.5-27B | all-task | 100 | 640 | 472 | 472 | 80 | 73.75% | Robotouille summary-level runtime counters |
| Robotouille Sync / HaReCAP s=2 / Gemma4-26B | all-task | 100 | 4,088 | 2,691 | 2,691 | 1,868 | 65.83% | Robotouille summary-level runtime counters |
| Robotouille Async / HaReCAP s=2 / Gemma4-26B | all-task | 100 | 3,047 | 1,798 | 1,798 | 1,084 | 59.01% | Robotouille summary-level runtime counters |
| ALFWorld / Qwen3.5-27B / both-success | both-success | 123 | 3,660 | 681 | 576 | 2,979 | 15.74% | Paired tasks recomputed from ALFWorld raw jsonl |
| ALFWorld / Qwen3.5-9B / both-success | both-success | 83 | 2,420 | 547 | 470 | 1,873 | 19.42% | Paired tasks recomputed from ALFWorld raw jsonl |
| ALFWorld / Gemma4-26B / both-success | both-success | 82 | 2,524 | 575 | 471 | 1,949 | 18.66% | Paired tasks recomputed from ALFWorld raw jsonl |

## Missing or Partial Raw Aggregates

- `Robotouille Async / HaReCAP s=2 / Qwen3.5-27B`: raw files are split between `outputs/recap_skill/2026-05-18_harecap_configtemp_complete_aligned_parallel_support2_async25_full` and `outputs/recap_skill/2026-05-19_harecap_support2_async25_missing_resume`, with no single top-level `asynchronous.summary.json`. Do not report a merged trigger count without reconstructing task-level alignment from shard partitions and per-task summaries.

- `Robotouille / Qwen3.5-9B`: related raw directories exist, but the final paper table currently reports only end-to-end success rates; no single top-level summary was found in the scanned paths.

- Robotouille both-success cost/counter statistics require careful mapping from shard `partition.json` to per-task `recap_skill_summary_*.json` and matching ReCAP baseline cost files. The all-task counters above are directly available and safer to report as mechanism evidence.
