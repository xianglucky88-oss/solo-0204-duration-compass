# WO-DC-REP-20261212-01 — grouped annotated training delivery

- 指定轮数（含第 0 轮输入模型复核）：8
- 窗口数：6
- 初始总对数证据：`-45.430466339525`
- 最终轮发布模型总对数证据：`-32.400075701951`
- 工单事先公布最低最终证据：`-39.0`

## 验收核对

- `monotonic`: **PASS**
- `target`: **PASS**
- `duration_positive_and_support`: **PASS**
- `published_evidence_recheck`: **PASS**
- `exhaustive_evidence`: **PASS**
- `exhaustive_published_round_evidence`: **PASS**
- `cross_run_equivalence`: **PASS**
- `published_cross_run_equivalence`: **PASS**
- `representative_scenarios`: **PASS**

## 集中训练与两种整窗分站分配

- `whole_window_halves`: max parameter abs error `3.331e-16` (limit 1e-09); max evidence abs error `7.105e-15`; all rounds `True`
- `whole_window_interleaved`: max parameter abs error `3.331e-16` (limit 1e-09); max evidence abs error `7.105e-15`; all rounds `True`
- 从各轮 `model.json` 重新加载并复核：最大参数绝对误差 `3.331e-16`，最大证据绝对误差 `7.105e-15`，全部通过=`True`。

## 逐轮证据

| 轮次 | 集中训练总对数证据 | 相邻增量 | 单调容差核对 |
| ---: | ---: | ---: | --- |
| 0 | `-45.430466339525` |  | PASS |
| 1 | `-33.744132793233` | +11.686333546292 | PASS |
| 2 | `-32.949868890392` | +0.794263902841 | PASS |
| 3 | `-32.565078096118` | +0.384790794274 | PASS |
| 4 | `-32.439291465303` | +0.125786630815 | PASS |
| 5 | `-32.408442859412` | +0.030848605891 | PASS |
| 6 | `-32.401772384570` | +0.006670474842 | PASS |
| 7 | `-32.400374852405` | +0.001397532166 | PASS |
| 8 | `-32.400075701951` | +0.000299150454 | PASS |

## 代表性小批场景

- 共享时长组：shared_alpha_beta_duration=shared_alpha,shared_beta
- 无机会组并沿用上一轮分布：dormant_unobserved_group
- 标注失效原最优路径窗口 `W02-OVERRIDE-RRR-QP`：违反边界 [3]；标注后可行，最优标注路径得分 `-11.228569229488`。
- 可独立确定分段小窗 `W01-DETERMINISTIC-QQP-X`：穷举路径数=1，与声明真值一致=`True`。

## 交付文件

- `runs/central/round-*/model.json`: 集中训练每轮发布的完整模型。
- `runs/<allocation>/round-*/model.json`: 两种整窗分配的分站聚合训练每轮模型。
- `verification/evidence-recheck-*.json`: 从已发布 JSON 模型和同版窗口重新计算的证据。
- `verification/exhaustive-round-evidence-central.json`: 对每轮已发布模型的小窗独立穷举复核。
- `verification/published-equivalence.json`: 从各轮发布模型 JSON 复核集中/分站参数与证据。
- `summary.json`: 全部容差、单调性、目标和场景核对结果。

