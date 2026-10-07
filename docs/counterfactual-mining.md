# 候选池审计与按成员困难样本挖掘

本阶段只产出可复核的质量报告和 random/hard 配对清单，不训练最终扩增模型，不据此宣称 FNR 改善。设计日期：2026-09-25。

## 输入与运行

复用 `single-peptide-structure-neg20` 冻结实验：q01 cohort、neg20 额外错误池、完整关系图、5 个 outer fold × 5 个成员的 F/V/C/T。F 为拟合集，V 为正式早停集，C 为正式 OOF 校准集，T 为外部测试集。沿用已有连接分组，不按 rep 重划分。

候选使用现有 `label_dev_train_counterfactual_psms.json` 和生成 manifest。原候选 features.csv 若只有 B 特征，必须补提取 QDS；不能把缺失 QDS 填成 0 后评分。提取读取原始 PFB，复用原输入与参数，写入新目录。

```bash
# 提取 QDS → 审计 → 按成员挖掘；默认全部 25 个成员
make counterfactual-2da-mining

# 可先只做一个成员，其余成员在随后不带参数的运行中补齐
make counterfactual-2da-mining MINING_MEMBER_ARGS='--outer-fold 0 --member 0'

# 若已有 QDS 特征，可分步运行
make counterfactual-2da-mining-audit
make counterfactual-2da-mining-mine
make counterfactual-2da-mining-verify

# PFB 不可读时，只产出元数据预审和成员合法候选范围
make counterfactual-2da-mining-preflight
```

可覆盖路径：`MINING_REFERENCE`、`MINING_FEATURE_CONFIG`、`MINING_FEATURE_OUTPUT`、`MINING_FEATURES`、`MINING_MANIFEST`、`MINING_CONFIG`、`MINING_ROOT`。默认正式输出为 `runs/spec_trainer/counterfactual-2da-mining/`，预审为同名加 `-preflight`。预审使用 `COUNTERFACTUAL_2DA_FEATURES`，不会假装完成困难度评分；恢复存储后仍须运行正式入口。脚本不隐式重生成候选或覆盖冻结实验。

## 质量审计

1. 核验生成来源、银标签声明、query 唯一性、父序列/家族关系、原始观测坐标、生成清单一致性、20 ppm precursor 兼容性，以及 0.02 Da 理论碎片变化至少两个位置。
2. 将所有特征行、未提取的 manifest 候选及声明父序列加入完整关系图。I/L 等价和所有家族连接先于质量筛选处理；新连接若合并多个冻结组，整个相连组件的候选排除。
3. 父观测必须与冻结 q01 正确鉴定的序列、raw、charge、RT、precursor m/z 对齐；坐标只允许 float32 序列化精度差，不能用宽质量窗模糊匹配。检查父观测已有 B+QDS 特征没有变化。
4. 保留所有候选及排除原因。按 C/K/L 汇总可用数、组数、每父观测候选数、弱端 precursor 强度、逐电荷配对数量、共同峰组位置覆盖和最大空缺的分位数。

2026-10-05：可选 L+ 仍归类为 L，但 `generator_variant` 区分原 L、L+ 和未声明版本的历史输入。审计记录各版本数量，拒绝同一池混用 L/L+；对 L+ 额外复核 SILAC 声明、局部替换、K/R 数量、轻重理论碎片重合度、选择分数与预算字段。L+ 的理论排序与后面的 crossfit 模型困难度是不同阶段，后者仍须使用真实提取特征。配置与边界见 [L+ 对照](silac-improvements.md#可选的-l-生成对照) 和 [研究记录](research/2026-10-05-counterfactual-generator-upgrades.md)。

这不是独立真值确认：人源/污染库排除声明来自原生成 manifest，本步骤未重新搜索 FASTA；理论碎片差异不保证差异离子实际可观测。生成 label=0 始终为 silver，不能视为真实 trap。

## 成员内部挖掘

首次固定使用 L（local mass-gap）候选和 B+QDS 模型，暂不使用 R 消融结果调规则。

- 每个成员的实测数据仅为 F + 不与 V/C/T 连接的 neg20。候选父观测必须在该成员 F 内。
- 高信号的两个门槛为弱端 precursor 最大强度、同电荷配对离子数。仅用成员 F 的 QDS 可用正确鉴定，先按 group 求中位数，再取这些中位数的 50% 分位数。两个门槛均须通过；阈值写入审计。没有使用漏检的 109 条、正式 V/C/T 或测试错误分布选门槛。
- 同一父观测至少保留两个不同候选。固定哈希选择每组一个父观测，再固定哈希选最多 500 组，random/hard 使用相同父观测与数量。上限可设 0 表示全量，但更改配置须创建新输出目录。
- 用合法实测拟合数据做 3 折 group crossfit；候选由不含其父组的模型评分。每个挖掘器的早停集再从其内部训练组划分；正式 V/C/T 均不参与。每侧必须有两类，否则报错，不退回有泄漏的划分。
- random 按固定哈希选择；hard 在同一父观测内选择最高 trust_score。不同挖掘模型的分数不做全局排名。两臂可以选中同一候选，报告重合数量和比例，不强行制造差异。

配置固定 seed=20260925、3 折、400 轮上限、60 轮早停、内部 valid_size=0.15、4 CPU 线程。具体模型参数来自冻结 B+QDS+neg20 参照配置。一个正式成员需要 3 个内部挖掘模型，全部为 75 个。首次设计是可复核试验设置，不代表这些参数已经最优。

## 产物与复核

- `quality_report.md`、`quality_audit.json`、`quality_counts.csv`、`quality_distributions.csv`：质量报告和描述统计。
- `candidate_pool.csv`：所有提取候选、特征、组、父观测、资格与排除原因。
- `members/fold_X_member_Y/formal_membership.csv`：正式 F/V/C/T 与合法 neg20 的样本归属。
- `candidate_membership.csv`：该成员每条候选被保留/排除的原因。
- `mining_membership.csv`：每个实测样本在各内部模型中的 fit/early_stop/heldout 归属。
- `mining_predictions.csv`：每条评分候选的父组、挖掘折、trust_score/error_score。
- `selected_candidates.csv`：等数量 random/hard 配对清单；没有把这些标签加入真实验证集。
- 成员 `audit.json`、`miner_*.txt`、`complete.json` 和根目录协议/校验文件：完整参数、输入/代码/模型哈希，断点续跑先校验，漂移即报错。中断的未完成成员会重新计算。
- 无合法配对时明确记录 `no_eligible_pairs`，输出空表与原因，不伪造挖掘结果。
- 预审模式输出 `preflight_members/fold_X_member_Y.csv` 和 `preflight_member_summary.csv`，状态恒为待 QDS 门槛与 crossfit 评分；禁止直接用于困难扩增训练。

存储仍使用 label=1 正确、label=0 错误，trust_score 越高越支持正确；error_score=1-trust_score。报告附带 `error_identification_positive_v1` 语义。本阶段不计算固定 FPR 工作点。

2026-10-04：三臂等数量训练已由 `tools.silac_negative_validation` 接入：真实训练、随机高信号候选扩增、困难高信号候选扩增。特征、成员分组、真实校准和真实测试保持不变，按成员 OOF 阈值、外部多数投票评估实际 FPR/FNR；运行入口与权重/早停独立实验见 [SILAC 统一实验框架](silac-improvements.md)。挖掘默认仍为 L，也可在新的配置和快照中选择 C 或 K。当前挖掘分数不能当作效果结论。既往测试集已被用于探索特征，最终确认还需要锁定后未用于设计的独立测试数据。
