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

换版后验示例：

```python
from durationcompass import Candidate, Receipt, Revision, Window, bind, deliver, prepare

revision = Revision(model, ((0.2, 0.8), (0.7, 0.3)))
binding = bind(revision, ('quiet', None, 'quiet'))
window = Window('w', binding, (Candidate(1, 'v1'), Candidate(2, 'v2')))
ledger = deliver(prepare(window), (Receipt('v1', 1.0), Receipt('v2', 1.0)))
assert ledger.ready and abs(sum(m for _, m in ledger.moments) - 1) < 1e-12
assert ledger.boundaries[0] == 1.0 and ledger.boundaries[-1] == 1.0
```

## 输入和运行边界

要求输入窗口恰好由完整状态段覆盖，段采用左闭右开索引，相邻段必须属于不同状态。时长质量按从一开始的长度定义，未知观测 `None` 被边际化。计算采用对数域，零质量窗口的证据为负无穷。无概率质量的路径不可输出。训练按完整观测窗口进行，并提供独立小窗枚举。

换版窗口允许一段真实状态跨越换版时刻：每个候选帧界登记旧版与新版读数的条件概率，再按回执（正权重或明确排除）给出时刻后验与原帧界段界后验。回执同版重送只计一次，更正可把排除改为获准。只有回执已齐且获准候选具备观测支持时才归一化；冲突、未齐、全部获准候选无支持分别返回非归一化状态。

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
| `python3 -m durationcompass.demo changeover` | 回执齐备且获准候选有支持时给出归一化的换版时刻与原帧界后验 |

每个命令以固定输入执行实际入口并检查结果，成功打印 `PASS`。目前以运行样例和算法参考器验证，完整测试套件延后建设。
