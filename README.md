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
from durationcompass import Model, RuleBook, infer_rule, review
from durationcompass.prepare import build
from durationcompass.traceback import Segment

model = Model(('idle', 'busy'), ('quiet', 'pulse'), (1, 0),
              ((0, 1), (1, 0)), ((1,), (1,)), ((1, 0), (0, 1)))
rule = RuleBook(
    ('idle_open', 'busy_run'), ('idle', 'busy'), ('idle_open',),
    (('idle_open', 'busy_run'), ('busy_run', 'idle_open')), ('idle_open',),
)
result = infer_rule(rule, build(model, ('quiet', None, 'quiet')))
assert tuple(segment.state for segment in result.path) == ('idle', 'busy', 'idle')
assert result.mass == 1.0
verdict = review(
    rule, model, ('quiet', None, 'quiet'),
    (Segment(0, 1, 'idle'),),
)
assert verdict.status == 'completable'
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
| `python3 -m durationcompass.demo rule_infer` | 条款规则下整窗总质量与最优稿，且多解释物理分段只计一次 |
| `python3 -m durationcompass.demo rule_review` | 核稿三分类：恰好覆盖且合法、仍可补全、已无合法补全 |
| `python3 -m durationcompass.demo rule_batch` | 独立进程双分配（DP/穷举）结论一致并按峰值驻留核对 |

每个命令以固定输入执行实际入口并检查结果，成功打印 `PASS`。目前以运行样例和算法参考器验证，完整测试套件延后建设。

## 工单条款规则

观测与状态模型只描述帧级似然；审核方需要的额外整窗判定由工单的条款规则给出。`RuleBook` 声明允许起始的条款、连接两个完整状态段的有向条款连接，以及允许终止的条款，每个条款绑定一个模型状态。

- 规则感知推断 `durationcompass.ruleinfer:infer` 以“边界、末段状态、可达条款子集”为 DP 单元。一个物理状态序列的可达子集是确定的，因此同一物理分段即使有多种条款解释也只落入一个单元、只贡献一次概率。交付合法物理分段的总概率 `mass` 与最优完整稿；同分时按工单登记的边界顺序、再按状态顺序排序。
- 核稿入口 `durationcompass.rulecheck:review` 让核稿员持同版规则和观测核对已写好的完整状态段，区分 `complete`（恰好覆盖窗口且合法，沿用原模型得分）、`completable`（仍可在原窗内补全，缺测仍占帧）和 `dead`（无法补成合法完整稿）。
- 独立穷举 `durationcompass.rulecheck:legal_physical_paths` / `cross_check` 用不依赖 DP 的枚举给出可核对结果，覆盖一个物理分段多种解释、前缀已无合法补全和最高分并列。正常非零概率相对误差不超过十亿分之一，真实零质量单列且保持精确为零。
- 工单批量 `durationcompass.workorder:accept_batch` 为每个窗口启动独立验收工作进程，按进程实际峰值驻留字节核对工单上限，并要求 DP 与穷举两种整窗分配下合法性、最优稿身份一致；无合法完整稿的窗口在 `rejected_windows` 中另报。
