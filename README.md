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

### 共享时长组与段界标注

状态可分成**共享时长组**：同组状态共用一套时长分布，组内允许时长集合必须完全相同且不得出现零质量长度；读数与转移规律仍按状态各自独立。`Model(..., groups=(("a","b"),("c",)))` 声明分组，未声明时每个状态自成一元组。

窗口可附**段界标注**，以窗内整数帧界登记并带身份名：`calibrate(model, sequences, steps, annotations={1: ("pin-one", (2,))})`，同一窗口可挂多个标注。标注相互矛盾时（同一身份重复且帧界不同、帧界越出窗口、帧界多到长度容纳不下）或在该轮输入模型下整批没有任何同时满足读数与标注且有正概率的分段时，抛出 `AnnotationError`，其中列出受影响的窗口号与标注身份，并拒绝发布该批。

`calibrate` 每轮发布该轮完整模型与该模型在同一批观测及标注下的总对数证据（`Training.rounds`、`Training.history`）。证据逐轮核对、在容差内不得降低；`minimum` 为工单事先公布的最低证据。某组若在本轮模型下整批都没有机会（任何正概率分段都不含它），沿用上一轮时长分布。`audit_rounds` 以每轮实际发布模型与同版窗口重新计算证据。

`federated(...)` 以同一训练器、同一初始模型与轮数，按 `allocation="block"` 或 `"stripe"` 把窗口分给各分站，分站只读本地窗口、汇聚期望计数后发布同一模型。`compare(central, distributed)` 逐轮核对参数与证据：参数绝对误差与有限证据误差均不超过工单容差（证据取 `max(1e-9, 1e-9*|集中值|)`）。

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
| `python3 -m durationcompass.demo grouped_training` | 共享组、无机会组、失效最优路径的标注窗、逐轮证据与分站汇聚一致 |

每个命令以固定输入执行实际入口并检查结果，成功打印 `PASS`。目前以运行样例和算法参考器验证，完整测试套件延后建设。
