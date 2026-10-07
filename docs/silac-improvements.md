# SILAC 特征、负样本与评价的统一实验框架

实现日期：2026-10-04。当前阶段交付可执行代码、冻结协议、审计和小规模测试；尚未用真实质谱重新运行这些实验，不能据此声称识别效果提高。

## 研究问题与实验安排

先完成 SILAC 的方法开发，再将同样的验证原则迁移到其他代谢标记。原来的 Q/D/S 结构特征、R 稳定性特征与 C/K/L 候选生成器继续复用。本框架把之前止于“负样本分析/候选挖掘”的流程接到正式训练和评价。

| 阶段 | 固定条件 | 比较内容 | 回答的问题 |
|---|---|---|---|
| `structure` | 原冻结 q01 cohort、分组和训练设置 | B、B+Q、B+D、B+S、B+QDS | 哪些结构特征有效？ |
| `neg20` | 相同 q01 早停、校准、测试 | B/B+QDS × 是否只在拟合中增加真实 neg20 | 增加真实错误是否有效？ |
| `reliability` | B+QDS、同一 neg20 与所有分组 | 是否加 R × 是否删 b/y/all 总计数 | 稳定性与计数特征各有什么贡献？ |
| `mining` | 每个成员自己的合法真实拟合数据 | C/K/L 质量审计；指定来源的 random/hard 配对 | 候选是否合格，是否足够困难？ |
| `augmentation` | B+QDS、相同真实拟合数据、相同 F/V/C/T | `real`、`random`、`hard` | 合成扩增有效吗？困难选择优于随机吗？ |
| `weighting` | 真实 q01+合法 neg20；无合成扩增 | B/B+QDS × 不加权/错误加权 | 训练目标的类别权重是否限制错误检出？ |
| `early-stopping` | 同上；固定不加权 | B/B+QDS × AUC/FNR@FPR5 早停 | 早停指标是否影响低误报区间的检出？ |

`augmentation` 的主比较为 `hard_vs_random`，另外两项为探索性分析。`weighting` 的主比较为 `qds_weight_effect`，`early-stopping` 为 `qds_stopping_effect`。这些是不同问题的开发实验；不能在同一测试集反复挑最优设置后，继续把该测试集作为独立确认。

```mermaid
flowchart TD
  G[C/K/L 生成或复用既有候选] --> E[候选 B+QDS 提取]
  Q[q01 全量 QDS 提取] --> S[冻结结构特征消融]
  N[neg20 全量 QDS 提取] --> A[真实 neg20 拟合扩增]
  S --> A
  A --> M[成员内高信号门槛与父组留出挖掘]
  E --> M
  M --> T[real / random / hard 等预算训练]
  A --> R[R 稳定性消融]
  A --> W[独立权重实验]
  A --> V[独立早停实验]
  T --> P[冻结真实测试：成员阈值加多数投票]
  R --> P
  W --> P
  V --> P
```

## 可选的 L+ 生成对照

2026-10-05 增加 `local_strategy=label_preserving_overlap`：保持父序列的 K/R 数量，在有尝试次数上限的合法池中，按轻/重理论碎片重合度的较小值排序。轻、重均需保留可区分碎片。它保留 `synthetic_local_mass_gap` 来源，以独立版本与审计字段区分；原默认 `random_mass_gap` 不变。L+ 不使用实测碎片锚点，仍为银标签候选，尚无真实数据优越性结论。

```bash
make silac-plan SILAC_IMPROVEMENTS_CONFIG=config/silac_improvements_lplus.yaml
make silac-preflight SILAC_IMPROVEMENTS_CONFIG=config/silac_improvements_lplus.yaml
# 恢复数据、检查路径后运行；写入独立输出目录
make silac-run SILAC_IMPROVEMENTS_CONFIG=config/silac_improvements_lplus.yaml \
  SILAC_STAGE_ARGS='--only augmentation'
```

该配方启用生成，仍是 5,000 父观测 pilot；每父 C/K/L 各 2 条，L+ 有效池目标 32、尝试上限 500。旧 L 与 L+ 不能混入同一快照。新配置仍依赖真实输入和提取 INI，预检报告缺失输入时不能直接训练。

比较原 L 时，应使用独立输出目录、相同父样本配方/抽样及原负样本配方重新生成，并保持真实分组、训练设置不变。现有 random/hard 等预算仅保证各快照内部；跨 L/L+ 的共同父观测与等预算选择还需要另行锁定，不能把两次默认运行当作已控制候选覆盖差异的比较。科学依据、局限和后续方向见 [生成器研究记录](research/2026-10-05-counterfactual-generator-upgrades.md)。

## 分组、拟合与银标签

一个外层 fold 内有 5 个成员，各自使用冻结的 F（拟合）、V（早停）、C（OOF 校准），共享该外层的 T（测试）。

- 候选必须来自这个成员 F 中的真实正确父观测。完整关系图先于质量筛选，I/L 等价、父子关系与家族连接不能跨越被冻结的组。
- 合法真实 neg20 与合成候选都只追加到 F。V/C/T 始终保持原来的真实 q01 样本、比例和特征；不把合成 label=0 当作测试真值。
- 生成标签保留 `label=0`，同时标记 `label_confidence=silver_generated_not_independent_truth`；数量记为 `n_synthetic_fit`，不冒充真实错误数量。
- 高信号门槛只由当前 F 的正确鉴定估计。内部挖掘器评分某个父组的候选时，其拟合和早停都不包含该父组。正式 V/C/T 不参与门槛或困难度选择。
- random/hard 使用相同父观测，一父观测各取一个候选，并固定每组最多一个父观测。两臂可选中同一候选，输出重合率；不能为了让 hard 显得不同而强行改变预算。
- 单个成员无合格配对可输出带表头的空池，并明确记录零扩增；25 个成员全部无配对则拒绝构建扩增实验。
- 拟合器另行复核父样本归属、标签、重复 ID、关联组、数值和特征覆盖。预测库缺失信息不能作为合成来源的捷径特征。

新增的训练器配置 `data.member_fit_augmentation_files` 是成员编号到 CSV 路径列表的映射，必须覆盖全部成员，并配合冻结的分组与内层划分。它与 `data.fit_augmentation_files` 分开：后者仍只接受真实 neg20。

## 权重和早停的含义

`training.fit_error_weight` 默认为 `1`，也可为正数或 `balanced`。balanced 的错误权重为 **当前成员真实拟合集的正确数 / 真实错误数**，含合法真实 neg20，不含银标签、V/C/T。存储中的错误是 label=0，因此不使用 LightGBM 的 `scale_pos_weight` 来放大错误。显式权重与 `is_unbalance`/非默认 `scale_pos_weight` 同时启用会报错。

`training.synthetic_weight` 默认为 1，只对银标签的拟合权重乘以该因子。改变该值要建新输出目录，作为独立敏感性实验；默认的 random/hard 对照使用相同值。所有早停评价、校准与测试均不加权。

`training.early_stopping_metric` 默认 `configured`，保持既有配置；独立早停实验支持 `auc` 和 `fnr_at_fpr5`。后者每轮只在 V 上通过 `cv_core.py` 计算诊断 FNR，低值更好。它不向 C 或 T 传递阈值；正式阈值仍在各成员 C 上重新校准。V 的错误数少时，这个指标会离散且不稳定，必须结合实验结果判断。

## 当前就能做的检查

```bash
make silac-plan
make silac-preflight
make silac-status
make silac-test
```

`plan` 和 `preflight` 只读，不提取特征、不训练、不创建结果目录。预检检查 INI/YAML 的直接输入，也检查 INI 内的 PFB、PSM JSON、生成用 FASTA、raw 划分表和训练模板。缺项时返回退出码 2，逐阶段列出缺项；“依赖完成后就绪”不表示上游已成功。

预检还使用正式入口的配置读取器，提前拒绝无效的生成/挖掘参数、非五成员训练模板、与独立干预实验冲突的预加权模板、混用 SILAC/C13/N15 和不一致的生成数据划分。顶层权重必须为有限正数（错误权重另允许 `balanced`），直接及嵌套外部输入必须位于输出根目录之外。生成模式会报告各来源的候选数量和 `max_parents`；挖掘选择了未启用的生成来源时，预检失败。污染物 FASTA 是可选输入，留空不报缺失。

`silac-test` 使用临时目录中的微型数据运行生成、提取恢复、挖掘、真实 LightGBM 训练和评价相关回归，不需要实验原始质谱。它先检查包括 LightGBM 在内的测试依赖，缺少依赖时直接失败，避免跳过模型测试后误报环境已就绪。运行环境可以用 `make silac-test PY=/path/to/python` 指定。

默认配置为 `config/silac_improvements.yaml`。目前工作区缺少原来的 q01/neg20/候选提取 INI、原 q01 特征和冻结 outer manifest 等文件，需要在可计算机器上恢复对应输入或修改路径。不要临时重新划分测试集来绕过 manifest 缺失。预检只是输入与依赖检查，不能替代提取后质量审计。

## 数据恢复后统一运行

```bash
make silac-run

# 只运行指定研究及其依赖，不要求无关研究的数据
make silac-run SILAC_STAGE_ARGS='--only weighting'
make silac-run SILAC_STAGE_ARGS='--only reliability augmentation'

# 使用自己的路径、运行目录或配方
make silac-run SILAC_IMPROVEMENTS_CONFIG=config/my_silac_improvements.yaml
```

默认 `generation.enabled: false`，复用现有候选 JSON/manifest。设为 true 时，框架复制 parent/negative 配方到新目录，生成 C/K/L，调整候选提取的输入路径，输出全部置于 `output_root/generated/`。原配置和已有数据不会被覆盖。既有生成配方默认是 **5000 parent pilot**；若要全量，在独立配方中将 `max_parents` 设为 0，保留其他生成约束，并使用新的输出目录。

生成候选后，隔离的提取配方会明确设置 `search_engine_type=0`，保证按自定义 JSON 读取。当前 C/K/L 生成器只支持 SILAC；C13/N15 的提取支持不能等同于其负样本生成和完整实验已验证，预检会拒绝把这两种标记接入 SILAC 生成阶段。

若本次计划包含挖掘，生成配方必须保留 `include_parent_positives=true`，以便提取父观测特征并对齐冻结的正确鉴定；关闭时在预检阶段报错。单独运行生成阶段仍可按生成器原有接口省略父观测。

挖掘默认 `candidate_source: synthetic_local_mass_gap`（L）。也支持 `synthetic_composition_shuffle`（C）和 `synthetic_kr_position_shuffle`（K）：复制 mining YAML，修改这个字段，再在独立 pipeline 配置中引用。每个快照一次只挖掘一个来源，避免 random/hard 同时改变来源混合比例。C/K/L 的合格父观测可能不同，跨来源结果不能当作等父样本比较；若正式比较生成器本身，还需预声明共同父观测/数量预算。默认流程已经审计全部来源。

默认完整运行包括 5×5×5 个 QDS 模型、5×4×5 个 neg20 模型、5×4×5 个 R 模型、最多 25×3 个挖掘器、5×3×5 个最终扩增模型，以及两个各 5×4×5 的训练策略实验，共最多 **675 个模型**。微型测试只验证正确性；实际耗时取决于数据量。先 `--only` 单个研究/已有的 mining 单成员入口检查资源，再统一运行。

已有完整 neg20 冻结包时，可以直接构建后三个研究，无需走整条 DAG：

```bash
python -m tools.silac_negative_validation build \
  --study augmentation \
  --reference-root runs/spec_trainer/single-peptide-structure-neg20 \
  --mining-root runs/spec_trainer/counterfactual-2da-mining \
  --output-root runs/spec_trainer/silac-augmentation

python -m tools.silac_negative_validation run \
  --study augmentation \
  --reference-root runs/spec_trainer/single-peptide-structure-neg20 \
  --mining-root runs/spec_trainer/counterfactual-2da-mining \
  --output-root runs/spec_trainer/silac-augmentation
```

`build` 只冻结数据、成员清单、配置及哈希，便于计算前审阅。`train`、`summarize`、`verify` 可分别调用。weighting/early-stopping 不需要 `--mining-root`。

## 续跑与产物

统一目录中的 `pipeline_state.json` 记录已完成/运行中/失败阶段，`<stage>.log` 记录子进程输出。完整阶段复用前验证输入、输出和代码；普通中断后重试未完成阶段，内部训练器复用校验通过的完整外层训练任务，挖掘器复用完整成员。失败训练任务中的部分模型会随该任务重训，不宣称逐 boosting iteration 续训。

统一入口把 `.pipeline.lock` 传给阶段子进程。主进程被 SIGKILL 后，只要生成子进程仍存活，第二次运行就不能重写配方、清理生成产物或启动新生成器；子进程退出后才能重试。生成阶段将 PSM JSON、`.manifest.json` 标记信息、TSV 和审计 JSON 一起视为完整产物，缺少或改动任何一项都不能复用。

特征提取仅在所有任务得到有效结果、预期后过滤数量一致时标记完成；逐条处理异常、整批失败、进程池崩溃和未知 raw 跳过都使提取失败。`features.csv.extraction_audit.json` 分别记录提交任务、成功、失败/未返回、未知 raw、heavy-out-of-range 过滤和输出数量。发布 CSV 前先写 `.PARTIAL_INCOMPLETE`，成功发布并校验后才移除；包装脚本、续跑和下游构建都拒绝带该标记的输入。

提取中断后，`--resume` 验证本框架的尝试记录、配置、代码和已冻结输入，再将未完成目录整体保留到同级 `.<stage>.incomplete-attempts/`，从新目录重试。完整但内容异常的结果、未知归属目录和发生输入漂移的尝试都直接拒绝，不覆盖；旧版提取记录需要新输出目录。独立提取入口持有同级文件锁，并把锁传给提取子进程：包装进程被强制终止后，只要子进程仍在运行，续跑就不能移动其工作目录。

统一入口在配置、输入、代码或已记录的运行库版本改变时拒绝复用，要求新输出目录。框架不覆盖没有自身状态记录的已有产物。原始大质谱文件采用路径、大小和 mtime 检查，假设原始数据不可变；其余已声明输入与结果采用 SHA-256。QDS、neg20、R 消融及最终三类研究共用产物校验：所有模型、OOF 预测、外部预测和 suspects 表必须具有完整且匹配的哈希，缺少哈希的旧产物不能直接复用。

公共训练入口现在持有 `.training.lock` 的操作系统文件锁，并传给模型训练子进程。协调进程被强制终止后，存活的子进程继续阻止重试；全部退出后锁自动释放。空锁文件会保留，**文件存在不等于训练仍在运行，不需要删除**。如果发现历史版本遗留的 `.train.lock`，仍会明确拒绝运行；需先确认旧 PID 已退出，不能自动删锁绕过旧进程。

自定义 PSM JSON（`search_engine_type=0`）的 `.manifest.json` 也纳入输入指纹。SILAC 允许兼容没有 sidecar 的历史输入，但新增、删除或修改 sidecar 都会使旧结果失效；C13/N15 缺少 sidecar 会在预检时报错。父样本生成所读取的可选输入 sidecar 同样受检查。

启用 `[speclib]` 时，预检查同时检查谱库目录的 `pepdata.pdb`、`pepdata.rt.predb`、`pepdata.ms2.predb` 以及 FASTA 和修饰文件的存在与可读性。谱库目录内全部文件的相对路径和 SHA-256 组成指纹，增删文件或修改内容都会使旧结果失效；FASTA 和修饰文件也单独核验。完整谱库哈希会增加预运行和续跑检查的读盘时间。

每个最终研究目录包括：

- `protocol.json` / `artifact_checksums.json`：研究设计、特征清单、主比较、输入和代码哈希。
- `folds/`：相同真实数据、真实 neg20、逐成员 F/V/C/T 记录和 random/hard 的候选特征 CSV。
- `fit_audit.json`：真实/银标签数量、成员 ID 摘要、权重设置、配对预算与重合率。
- `configs/` / `training/`：每个外层 fold 和训练臂的配置、5 个成员模型、OOF/外部预测、成员校准阈值及结果。
- `summary.csv` / `summary.json` / `report.md`：真实测试结果。
- `paired_comparisons.csv` / `transitions.csv`：配对的错误召回/FPR 变化、按冻结 group 分层 bootstrap 的区间、恢复/新增 FN 与 FP。

存储一直为 label=1 正确、label=0 错误，模型输出 trust_score；评价使用 error_truth=1-label、error_score=1-trust_score。正式外部工作点是 **每成员 C 阈值 + 多数投票**；均值分数只用于排序指标。报告同时给出 `roc_auc`、`error_pr_auc`、`fnr_at_fpr5`、`error_recall_at_fpr10` 与三个工作点，并报告实际测试 FPR。测试标签回溯得到的工作点只存在 `retrospective_test_working_points` 中，不可部署。

已有测试集曾用于负样本分析和特征开发，因此所有报告明确为开发性证据。最终论文中的泛化结论需要冻结方法后，在未参与设计的数据上确认；跨数据集存在相同肽段时应报告序列重叠，不能称为未见肽段泛化。

## 运行后的统一验收

```bash
make silac-verify
# 验收范围应与本次运行范围一致，自动包含其依赖
make silac-verify SILAC_STAGE_ARGS='--only weighting'
```

`verify` 只读，核对状态中的评价语义、配置、代码、运行库版本，以及每个所选阶段的输入和输出指纹。所选阶段及其依赖全部完成且匹配时返回退出码 0；尚未启动、部分完成、内容漂移、旧语义或仍有进程持锁时返回 2，并输出逐阶段状态或阻塞原因。它不会训练、重写配置或重新生成研究报告；可用 CLI 的 JSON 输出接入批处理验收。

验收通过说明产物与冻结运行一致。研究效果需要另行读取各实验的 `summary.json`、`paired_comparisons.csv` 和质量审计，检查实际测试 FPR、错误召回、配对区间、候选覆盖率和 random/hard 重合率；不能只凭进程退出成功或单个 AUC 宣称改进。

真实运行前还必须恢复 q01 特征及原 outer manifest、提取 INI 与原始数据路径，并明确本次使用 pilot 还是全量、挖掘 C/K/L 中的哪一类。待数据恢复后才能判断特征缺失率、合法扩增预算、阈值稳定性及实际资源用量。SILAC 开发完成后的独立确认集和 C13/N15 实验数据仍需另外准备。

## 验证

```bash
make silac-test

# 也可直接运行同一组测试
python -m pytest tests/test_silac_negative_validation.py tests/test_silac_improvements.py \
  tests/test_counterfactual_mining.py tests/test_cv_train.py tests/test_cv_core.py \
  tests/test_cv_training_contracts.py tests/test_extraction_consumer_integrity.py \
  tests/test_extraction_integrity_resume.py tests/test_fragment_structure_validation.py \
  tests/test_fragment_structure_neg20.py tests/test_fragment_reliability_ablation.py \
  tests/test_silac_readiness.py tests/test_training_resume_lock.py
# 新增生成器回归也包含在 make silac-test 中
python -m pytest tests/test_counterfactual_negatives.py tests/test_counterfactual_lplus.py
```

测试覆盖父组泄漏、候选预算和空池、银标签、label=0 的权重、真实微型 LightGBM 挖掘/扩增训练、早停 FNR 的值级定义、正式投票结果、冻结输入漂移、重复运行和中断重试。真实数据的特征可用性与检出率尚待后续统一运行。

2026-10-05 修复后的回归还覆盖公共训练接口的完整真实训练/测试隔离（含空测试表拒绝）、回顾性工作点的输出位置、C/K/L 来源记录一致性、直接路径及符号链接的不完整 CSV 拒绝、提取失败计数与恢复、谱库依赖变化，以及包装进程被强制终止后存活子进程的互斥锁。

本轮补充了生成器存活期间的 pipeline 互斥、公共训练产物损坏/缺失/哈希覆盖不足、PSM sidecar 的增删改及别名路径、C13/N15 必需 sidecar 预检和生成产物 sidecar 校验的回归测试。

运行准备的回归还覆盖配置在提取前失败、嵌套输入与输出冲突、生成 JSON 的读取方式、训练进程中断及孤儿模型进程、只读验收的完整性/依赖/忙状态，以及未开始运行时不创建目录。
