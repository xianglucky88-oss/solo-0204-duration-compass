# solo-0204-duration-compass

显式离散时长的状态分段和校准回执。从允许缺测的离散读数推断完整覆盖的状态段，交付最优分段、状态占用与边界概率。

## 运行

在项目根目录使用 Python 3.11.2。只依赖标准库，无需安装步骤。

```sh
python3 -m compileall -q durationcompass
python3 -m durationcompass.demo decode
```

## 分组时长与段界标注工单

新增 `durationcompass.grouped`、`durationcompass.annotated`、`durationcompass.grouped_fit`
和 `durationcompass.workorder`，支持：

- 多个状态共享同一组允许整数时长及同一条时长分布；初始概率、转移和发射仍按状态独立更新。
- 窗内整数帧界标注作为强制段界，在对数域中做带约束前向/后向、EM 充分统计和总证据计算。
- 标注身份冲突、帧界越界或标注导致无正概率合法分段时，聚合报告窗口与标注身份，且不发布该批次模型。
- 同一训练器执行集中训练，以及两种整窗分配的分站统计聚合训练；逐轮比较发布参数和证据。
- 每轮模型写入 `runs/<run>/round-XX/model.json`，并从已发布 JSON 模型重新计算同版窗口证据。

复现代表性工单（包含共享组、无机会组、使原最优路径失效但可行的标注窗，以及唯一穷举分段小窗）：

```sh
python3 -m compileall -q durationcompass tests
python3 -m unittest discover -s tests -v
python3 -m durationcompass.workorder run \
  --work-order workorders/representative-grouped-work-order.json \
  --output artifacts/representative
```

当前代表性工单 8 轮的结果为：初始总对数证据 `-45.430466339525`，第 8 轮发布模型
`-32.400075701951`；工单公布最低线 `-39.0`（高于初始证据），最终达标。两种整窗分配
与集中训练的各轮参数最大绝对误差约 `3.3e-16`，证据误差约 `7.1e-15`，均远严于
`1e-9` 容差。完整核对见 `artifacts/representative/summary.json` 和
`artifacts/representative/delivery-report.md`。

拒绝路径可复现：

```sh
python3 -m durationcompass.workorder run \
  --work-order workorders/annotation-rejection.json \
  --output artifacts/reject-conflict   # exit code 2
python3 -m durationcompass.workorder run \
  --work-order workorders/infeasible-annotation.json \
  --output artifacts/reject-infeasible # exit code 2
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

每个命令以固定输入执行实际入口并检查结果，成功打印 `PASS`。目前以运行样例和算法参考器验证，完整测试套件延后建设。
