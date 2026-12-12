# solo-0204-duration-compass

显式离散时长的状态分段和校准回执。从允许缺测的离散读数推断完整覆盖的状态段，交付最优分段、状态占用与边界概率。

## 运行

在项目根目录使用 Python 3.11.2。只依赖标准库，无需安装步骤。

```sh
python3 -m compileall -q durationcompass
python3 -m durationcompass.demo decode
```

## 调用示例

```python
from durationcompass import Model, infer

model = Model(('idle', 'busy'), ('quiet', 'pulse'), (1, 0),
              ((0, 1), (1, 0)), ((1,), (1,)), ((1, 0), (0, 1)))
result = infer(model, ('quiet', None, 'quiet'))
assert tuple(segment.state for segment in result.path) == ('idle', 'busy', 'idle')
assert result.log_mass == 0.0
```

## 输入和运行边界

要求输入窗口恰好由完整状态段覆盖，段采用左闭右开索引，相邻段必须属于不同状态。时长质量按从一开始的长度定义，未知观测 `None` 被边际化。计算采用对数域，零质量窗口的证据为负无穷。无概率质量的路径不可输出。训练按完整观测窗口进行，并提供独立小窗枚举。

## 工作流验证

| 命令 | 预期行为 |
| --- | --- |
| `python3 -m durationcompass.demo decode` | 路线从开始到窗口末尾完整覆盖可回放得分 |
| `python3 -m durationcompass.demo posterior` | 每帧后验归一且分段数和边界计数一致 |
| `python3 -m durationcompass.demo likelihood` | 完整观测窗口与小样本穷举的质量一致 |
| `python3 -m durationcompass.demo calibrate` | EM 与证据记录相连且似然在容差内单调 |
| `python3 -m durationcompass.demo simulate` | 固定种子生成可评分的观测和真值 |
| `python3 -m durationcompass.demo audit` | 枚举路径数受硬限额保护且支持缺失符号对照 |
| `python3 -m durationcompass.demo transition_mass` | 边界的所有合法定向转换质量加总等于边界后验 |
| `python3 -m durationcompass.demo duration_counts` | 按长度加权还原窗口长度并与 EM 计数对照 |
| `python3 -m durationcompass.demo missing_symbols` | 通配位置质量等于逐符号填充后质量之和 |
| `python3 -m durationcompass.demo structural_zeros` | 训练后仍保持二维转移禁区与原始时长支持 |
| `python3 -m durationcompass.demo patrol` | 多站分片巡检：双分片对照完整参照、字节额度与精度全量快速验收 |

每个命令以固定输入执行实际入口并检查结果，成功打印 `PASS`。目前以运行样例和算法参考器验证，完整测试套件延后建设。

## 多站不同步采集的巡检档案（`durationcompass.patrol`）

在单路逐帧引擎之上新增多站分片、联合证据与可按对数字节查询的档案层，完整合同见 [`PATROL.md`](PATROL.md)。

```sh
python3 -m durationcompass.patrol.acceptance            # 完整验收（N 至 32768，82 项检查）
python3 -m durationcompass.patrol.acceptance --quick    # 快速矩阵
python3 -m unittest discover -s tests -v                # 15 项回归测试
python3 run_patrol_acceptance.py --workorder workorder.example.json
```

核心入口：

```python
from durationcompass.patrol import (
    PatrolModel, ChannelSpec, AffineFrame, Receipt,
    reconcile, fuse, Engine, deliver_window,
    ArchiveInterface, WorkOrder,
)

model = PatrolModel(states, initial, transition, durations, channels)
delivery = deliver_window(model, "win-1", frames=64,
                          receipts_or_shards=station_shards,
                          archive_id="win-1-station")
delivery.evidence.log_mass            # 每窗联合观测证据（对数域，-inf 表示无支持）
answer = delivery.engine.answers[0]   # 任一路相邻有效读数区间 (lo, hi] 的段界概率
# 交接后：新查询端只凭档案标识与查询条件，经计量接口取字节
with ArchiveInterface(delivery.archive.data) as interface:
    endpoint = interface.new_endpoint("win-1-station")
    ans = endpoint.interval_by_frames("temp", lo=3, hi=7)
    endpoint.bytes_used               # 本次查询接口实际交付的全部字节（含索引探测）
```

语义要点：

- 每路登记原始时标→共同整数帧的换算（有理仿射，支持取整规则与自定义换算）；区间按换算帧界**左开右闭** `(a,b]`，同一帧界的相邻读数结果严格为 `0.0`；缺测帧仍占用实际帧数（发射因子为 1）。
- 同刻独立读数按条件概率相乘共同生效；`(身份, 内容)` 相同的重复回执全局只算一次；坏时标与同身份内容冲突分别进入 `bad_timestamps` / `identity_conflicts` 报告并隔离。
- 两种站点分片（按站、按回执哈希）的对账结果、联合证据与全部区间结果均与同一批完整观测的独立参照（小窗穷举 / 高精度 Decimal）比较；普通非零值相对误差 ≤ `1e-9`，次正规保留可表示正支持（探针与 Decimal 的 ULP 距离为 0），真正无支持以独立状态/`null` 报告。
- 档案为版本化二进制（`BASE/MODEL/INDEX/REPORTS/FACTORS/ANSWERS`），固定模型、最长段长与路数后字节数随帧数线性增长；每次全新查询端仅读 `BASE + INDEX + O(log N)` 个 8 字节键探测与一条 32 字节记录，字节数计入工单给定的对数额度（示例工单下 `N=32768` 最大 391 B，限额 2624 B）。
- 也可用 CLI：`python3 -m durationcompass.patrol.cli build batch.json --out w.dcc` 与 `... query w.dcc --channel temp --lo 3 --hi 7`（JSON 输出含 `bytes_delivered` 与每次读事件）。

