# 显式离散时长的状态分段和校准回执

使用者是需要对有限离散序列进行显式状态时长建模、训练和复核的时序算法开发者。

要求输入窗口恰好由完整状态段覆盖，段采用左闭右开索引，相邻段必须属于不同状态。时长质量按从一开始的长度定义，未知观测 `None` 被边际化。计算采用对数域，零质量窗口的证据为负无穷。无概率质量的路径不可输出。训练按完整观测窗口进行，并提供独立小窗枚举。

## 核心实体

状态、离散符号、状态时长律、窗口观测、发送似然、对数消息、最大概率路径、边界后验、期望计数、校准结果。

换版场景额外用到：登记候选帧界、回执（正权重或明确排除）、更正、换版时刻后验、原帧界真实段界后验。

## 工作流合同

| 入口 | 正常行为 | 边界或失败 |
| --- | --- | --- |
| `durationcompass.results:infer` | 路线从开始到窗口末尾完整覆盖可回放得分 | 不可达的结尾无可输出路线 |
| `durationcompass.results:infer` | 每帧后验归一且分段数和边界计数一致 | 零证据样本无法归一化 |
| `durationcompass.likelihood:analyze` | 完整观测窗口与小样本穷举的质量一致 | 不可能的窗口返回负无穷 |
| `durationcompass.fit:calibrate` | EM 与证据记录相连且似然在容差内单调 | 不可能的训练窗口使整批拒绝 |
| `durationcompass.generate:simulate` | 固定种子生成可评分的观测和真值 | 非法段数无法仿真 |
| `durationcompass.audit:verify` | 枚举路径数受硬限额保护且支持缺失符号对照 | 不匹配的证据、边界或最优路径使核验失败 |
| `durationcompass.transition:at` | 边界的所有合法定向转换质量加总等于边界后验 | 对角转移概率始终为零 |
| `durationcompass.duration_histogram:counts` | 按长度加权还原窗口长度并与 EM 计数对照 | 缺少长段会造成预计覆盖帧数偏差 |
| `durationcompass.likelihood:analyze` | 通配位置质量等于逐符号填充后质量之和 | 未知显示符号拒绝解析 |
| `durationcompass.maximize:estimate` | 训练后仍保持二维转移禁区与原始时长支持 | 无效状态转移不能被训练引入 |
| `durationcompass.changeover:deliver` | 已齐且获准候选具备观测支持时给出归一化的换版时刻后验与原帧界后验 | 回执冲突、未齐或所有获准候选无观测支持时分别返回非归一化状态 |

## 模块职责

| 源文件 | 职责 | 入口或实体 |
| --- | --- | --- |
| `durationcompass/__init__.py` | Explicit-duration segmentation and exact-end inference over discrete observations. | `Model`, `analyze`, `decode`, `infer`, `calibrate`, `simulate` |
| `durationcompass/audit.py` | Check best-path, boundary and occupancy behavior against exhaustive paths. | `verify` |
| `durationcompass/backward.py` | Marginalize suffixes after each possible previous segment state. | `compute` |
| `durationcompass/boundaries.py` | Project segment endings to probabilities at every frame boundary. | `probabilities` |
| `durationcompass/calibration.py` | Measure truth-aligned predictive frame and boundary squared errors. | `Accuracy`, `report` |
| `durationcompass/decode.py` | Expose best-path inference for public model and observation objects. | `decode` |
| `durationcompass/demo.py` | Apply the complete-window model to partially observed sequences. | `example`, `main` |
| `durationcompass/duration_histogram.py` | Read conditional counts of durations from normalized segment posteriors. | `counts` |
| `durationcompass/emission.py` | Handle impossible observations without subtracting two negative infinities. | `prefix`, `window` |
| `durationcompass/fit.py` | Reestimate from full windows and publish an auditable evidence sequence. | `Training`, `calibrate` |
| `durationcompass/forecast.py` | Read unconditional cumulative duration support for model inspection. | `survival` |
| `durationcompass/forward.py` | Marginalize all prefixes whose last segment ends at each frame boundary. | `compute` |
| `durationcompass/generate.py` | Draw complete segments and return both observed symbols and hidden truth. | `simulate` |
| `durationcompass/likelihood.py` | Collect forward/backward messages and their common observed-window evidence. | `Messages`, `analyze` |
| `durationcompass/logmath.py` | Compute finite-state sums without exponentiating unscaled path weights. | `total`, `logarithms` |
| `durationcompass/maximize.py` | Re-estimate each row and retain its prior when it has no observed opportunity. | `estimate` |
| `durationcompass/model.py` | Describe identifiable state/emission labels and finite duration support. | `labels`, `Model` |
| `durationcompass/revision.py` | Score one window under both reading rules with the changeover at a fixed frame boundary. | `Revision`, `bind`, `messages`, `reading`, `enumerate_paths` |
| `durationcompass/changeover.py` | Deliver per-window changeover-moment and original-frame boundary posteriors from registered candidates and receipts. | `Candidate`, `Receipt`, `Window`, `Preparation`, `prepare`, `deliver`, `correct`, `batch` |
| `durationcompass/occupancies.py` | Project segment posterior mass onto each original frame and state. | `probabilities` |
| `durationcompass/pathscore.py` | Calculate the joint score of a user-supplied complete segment sequence. | `score` |
| `durationcompass/posterior.py` | Enumerate normalized segment masses conditional on an exact-end window. | `weights` |
| `durationcompass/prepare.py` | Bind concrete observations and numerical transition/duration tables. | `Prepared`, `build` |
| `durationcompass/reference.py` | Enumerate complete short-window paths without dynamic programming. | `enumerate_paths` |
| `durationcompass/results.py` | Package exact-end sequence inference into a single version-coherent result. | `Inference`, `infer` |
| `durationcompass/sample.py` | Sample one normalized categorical distribution from a caller-owned RNG. | `categorical` |
| `durationcompass/segments.py` | Enumerate exact-end segment transitions from a given frame or endpoint. | `starts`, `ends` |
| `durationcompass/stats.py` | Accumulate EM sufficient statistics while preserving structural zero cells. | `Counts`, `empty`, `add` |
| `durationcompass/traceback.py` | Recover a label-preserving half-open segment sequence from best predecessors. | `Segment`, `recover` |
| `durationcompass/transition.py` | Query the joint posterior of a specific transition across a boundary. | `at` |
| `durationcompass/verify.py` | Project exhaustive small-window paths to conditional frame/boundary results. | `marginals` |
| `durationcompass/viterbi.py` | Find the best complete segmentation with deterministic predecessor tie breaks. | `best` |
| `durationcompass/weights.py` | Validate user probability rows and canonicalize harmless normalization error. | `normalized` |

## 验证边界

本项目按 README 的本地命令验证输入、核心计算以及有限参考样例。完整测试套件延后建设。
