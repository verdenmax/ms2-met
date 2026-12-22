# ms2-met

> 利用代谢标记（SILAC、全 ¹³C、全 ¹⁵N）发展的 DIA MS2 检验技术 —— 对搜索引擎的鉴定结果做**正交独立验证**与特征提取。
>
> Independent, orthogonal DIA MS2 validation and feature extraction powered by metabolic labeling (SILAC, uniform ¹³C, or uniform ¹⁵N).

📖 **可视化使用说明 / Visual usage guide:** open [`docs/usage.html`](docs/usage.html)
（顶部可切换 **A 终端风 / C 科研风** 两种风格 · toggle between Terminal / Science themes）

SILAC 的 Q/D/S、R、负样本挖掘与冻结评价统一入口：
[`docs/silac-improvements.md`](docs/silac-improvements.md)；无真实数据时可运行 `make silac-test`，数据就绪后依次使用 `make silac-preflight`、`make silac-run`、`make silac-verify` 检查、运行或续跑、验收。

---

## 这是什么 / What is it

搜索引擎（DIA-NN / AlphaDIA / pFind）靠匹配理论谱图鉴定肽段，质控主流是 target-decoy (TDA)。
**ms2-met 提供一条正交验证**：同一肽段的轻标 / 重标两种形式 RT 相近、XIC 峰形相似。对一条轻标鉴定，
按配置的标记化学计算**重标 m/z**，在 DIA 谱图里找重标证据 —— 若轻 / 重标 XIC 峰形高度相关
（Pearson 高）则鉴定可信，否则疑似假阳性。最终把相关性等特征输出到 CSV，供训练 / 分析。

A search-engine identification of a *light* peptide implies a chemistry-specific *heavy* twin.
ms2-met computes its precursor/fragment m/z values, extracts XICs from the DIA run, and scores the light-vs-heavy
peak-shape correlation. High correlation ⇒ trustworthy ID; low ⇒ likely false positive. Features are
written to a CSV for downstream training / analysis.

Uniform ¹³C/¹⁵N mode currently supports unmodified peptides. Its
`ideal_full_label_exact_mass_v2` isotope-envelope model assumes 100% isotope purity and
100% biological incorporation: all C atoms are fixed heavy in C13 mode and
all N atoms are fixed heavy in N15 mode, while the remaining elements form
the residual natural-abundance M0/M1/M2 envelope. PTM elemental composition
and purity-aware lower-mass isotopologues are not implemented; unsupported
modified PSMs fail explicitly.

---

## 数据流 / Pipeline

```
mzML (DIA raw) + 搜索结果(DIA-NN/AlphaDIA/pFind/JSON)
        │
        ▼   main.py  ──reads──▶ config.ini ──▶ PairFlow
        │      ├─ LightResultManager ─▶ LightResult (PSM 列表 / list)
        │      └─ DataManager        ─▶ DIAData    (mzML→npz, mmap 共享 / shared)
        ▼
   分组(seq,charge,mods) + 正/负样本(label 1/0)
        ▼
   多进程特征提取 (≤25 workers, single_work)
     前体 MS1 XIC → 预测重标 m/z → 重标 MS1 XIC → Pearson
     逐 b/y 碎片: 轻标 MS2 XIC vs 重标 MS2 XIC → Pearson + 分位数统计
        ▼
   result.csv  ──▶ tools/extract_common (多引擎数据集) ──▶ tools/spec_trainer (训练打分)

[独立模块 / standalone, 未接入 pipeline]
   pFind 谱库 (pepdata.pdb + rt/ms2.predb + FASTA + modification.ini)
        └─▶ spectrum/speclib (流式解码) ─▶ tools/speclib_inspect (质量自校验 CLI)
```

完整可视化版本见 [`docs/usage.html`](docs/usage.html)。Full interactive diagram in the usage guide.

---

## 快速上手 / Quickstart

[示例配置](config.ini) 使用 AlphaPeptDeep 预测谱图，默认在预测特征中去掉 y1。
先按[安装与配置说明](docs/alphapeptdeep.md)准备模型，核对仪器、NCE 和输入文件。
也可以设置 `[speclib] source = ppred` 使用原谱库，或改为 `none` 关闭预测。

```bash
# 1 · 主流程特征提取 / run feature extraction → result.csv
python main.py --configpath config.ini --logpath ms2.log

# 2 · 批量跑多窗口 baseline / Makefile targets
make 2th        # 2Da 窗口
make 5th        # 5Da 窗口
make normal     # 变窗 / variable window
make all        # 顺序全跑 / run all

# 3 · 构造多引擎交并集数据集 / build union dataset
python tools/extract_common.py --configpath extract_2da_pfind_diann.ini

# 4 · 训练 / 评估分类器 / train scorer
cd tools/spec_trainer
python src/main.py --config config/<name>.yaml --name <name>

# 5 · 读取 pFind 谱库（独立工具）/ read spectral library (standalone)
python -m tools.speclib_inspect \
    --library-dir <谱库目录> \
    --fasta merge_human_ecoli_yeast.fasta --mod modification.ini \
    --element element.ini --aa aa.ini --mass-limit 300000

# 6 · 构造训练专用 synthetic hard negatives（两阶段，中间运行外部 DIA 搜索）
cp training_set_builder.ini.example training_set_builder.ini
python -m tools.training_set_builder generate --config training_set_builder.ini
# search generated FASTA in TRAIN raws, then extract ordinary features.csv
python -m tools.training_set_builder assemble --config training_set_builder.ini

# 7 · 从真实轻重标正例构造 counterfactual negative PSM（无需再次搜索）
# 上游过滤后 JSON 的 label_type=positive 是 parent 真值；准备阶段只执行
# raw split、去重、序列合法性和 provenance 审计。第一版仅支持无修饰 SILAC。
cp counterfactual_parents.ini.example counterfactual_parents.ini
python -m tools.counterfactual_parents --config counterfactual_parents.ini
cp counterfactual_negatives.ini.example counterfactual_negatives.ini
python -m tools.counterfactual_negatives --config counterfactual_negatives.ini
# 将 output_psms 作为 search_engine_type=0、feature_type=0 的输入，运行
# 普通 ms2-met 特征提取。Q 继承 parent 的 observed precursor/RT，但其
# light fragments 和 heavy shift 都由 Q 自己的序列计算。
```

仓库内另有 2Da 可复现 pilot 配置。质谱部分使用标准运行目录
`runs/counterfactual_2da_label_dev_train/config.ini`，其 raw、提取参数
沿用 `runs/baseline_2da_clean/config.ini`，替换输入 PSM JSON 和输出 features
路径，并关闭原始预测谱库；新合成序列没有配套预测谱，不能让谱库覆盖率
成为负例来源标志。FASTA 路径沿用 `extract_2da_pfind_diann.ini`。无需创建
额外的 heavy-confirmation CSV，可直接分步或一键运行：

```bash
make counterfactual-2da-parents
make counterfactual-2da-negatives
make counterfactual-2da-features
# 或：make counterfactual-2da
# 对已生成的 features.csv 运行独立的开发集 CV：
make counterfactual-2da-train
```

训练使用 `config/counterfactual/2da_label_dev_train.cv.yaml`：
`ms1_ms2_no_prediction` 特征集合配合 `evidence_observed` 队列，按来源记录
筛选数量。CV 在筛选前连接序列、parent 和 peptide group，确保父子假设及
同肽不同电荷不会跨折；直接传入不安全分组的训练调用会报错。
如果未来为全部候选补齐预测谱，可以另开带预测特征的实验。当前结果是
开发集 OOF 诊断；部署阈值和模型收益仍需独立真实 entrapment 测试集验证。

真实 entrapment 初版实验使用 counterfactual 与 2Da clean 错误的统一连通
分组，冻结 M-C、M-K、M-L、M-All 四套训练表和同一个测试表：

```bash
make counterfactual-2da-group-holdout \
  PY=/home/verden/.conda/envs/jianyan/bin/python \
  COUNTERFACTUAL_2DA_FEATURES=/path/to/counterfactual/features.csv \
  COUNTERFACTUAL_2DA_ENTRAPMENT_FEATURES=/path/to/baseline_2da_clean/features.csv \
  COUNTERFACTUAL_2DA_GROUP_HOLDOUT_ROOT=/path/to/output
```

完整的划分规则、审计字段、输出文件和结果读取方式见
[`docs/specs/2026-09-08-counterfactual-entrapment-group-holdout.md`](docs/specs/2026-09-08-counterfactual-entrapment-group-holdout.md)。

要直接检验“加入人工构造负样本是否改善未见真实样本上的 entrapment 错误
检测”，运行带 M-Real 对照的五折 nested effectiveness 实验：

```bash
make counterfactual-2da-effectiveness \
  PY=/home/verden/.conda/envs/jianyan/bin/python \
  COUNTERFACTUAL_2DA_FEATURES=/path/to/counterfactual/features.csv \
  COUNTERFACTUAL_2DA_REAL_Q01_FEATURES=/path/to/baseline_2da_clean/features.csv \
  COUNTERFACTUAL_2DA_EFFECTIVENESS_ROOT=/path/to/output
```

每个真实 q≤1% correct/entrapment 行只在一个外层测试折出现；同 peptide、
不同 Rep 及其 counterfactual family 均不能进入对应训练集。M-Real、分别加入
C/K/L 以及加入全部来源的五个模型共享相同测试行，正式 FPR 工作点使用训练侧
冻结的 inner-OOF/早停分组、成员阈值和多数投票；四个比较的成功判断使用
family-wise 校正。实验设计、预声明成功条件和输出说明见
[`docs/specs/2026-09-08-counterfactual-real-q01-effectiveness.md`](docs/specs/2026-09-08-counterfactual-real-q01-effectiveness.md)。

同一 parent 观测内的候选按 L/I 等价性去重，跨 raw 观测保留。使用
`training_set_builder assemble` 拼接 counterfactual 特征时，必须提供
query ID 及与 manifest 一致的 raw、RT、m/z；更新 parent 坐标后需要重新
提取特征。配置 heldout 后，每张非空输入表的每行都必须提供 raw 标识。

负例阶段默认使用 8 个进程，并按 parent 分块并行；每个 parent 的随机种子
独立，因此单进程和多进程生成的 PSM、manifest 及行顺序完全相同。仓库内
2Da 配置默认 `max_parents = 5000`，这是一次可审计的稳定哈希 pilot 抽样，
最多生成 5000 条 parent 正例和 30000 条候选负例。确认流程后，将
`config/counterfactual/2da_label_dev_train.negatives.ini` 中的
`max_parents` 改为 `0` 即处理全部 parent；该改动会改变数据集规模，不能
与仅修改 `workers` 混为一谈。进度、速度和 ETA 会输出到终端，最终 worker
数、抽样规则及实际数量也会写入 audit JSON。

数据路径只在上述现有风格的配置中维护，Makefile 不再重复列出 raw 或
FASTA。当前 raw split 与 2Da `config.ini` 一致，包含 9 个 PFB；若需要按
训练/测试留出，必须按连接后的 peptide/candidate family 划分。Replicate
只属于采集来源，不作为实验切分边界。

正式的 MS1/MS2 消融使用同一 eligibility 共同队列、按 `sequence`
分组的 5 折 CV，以及注册表中的固定特征组。先在 2da 上预跑，再运行三种
采集条件的完整 neg20 矩阵：

```bash
cd /path/to/ms2-met

make train-ablation-neg20-2da \
  FEATURE_ROOT=/path/to/ms2-met-runs-08-08

make train-ablation-neg20 \
  FEATURE_ROOT=/path/to/ms2-met-runs-08-08
```

`FEATURE_ROOT` 必须直接包含 `baseline_2da_neg20/`、
`baseline_5da_neg20/` 和 `baseline_normal_neg20/`。外部特征文件只读；生成的
配置、模型和 JSON 结果位于 `runs/spec_trainer/ablation/neg20/`。历史
`train-cv-neg20-all` 不执行正式 feature-arm 消融。

正式的 30 实验 CV 矩阵（clean/neg05/neg10/neg15/neg20，各含三个内部 CV
和三个跨条件测试）固定使用 `evidence_all`：MS1 observed + MS2 observed +
MS2 predicted，不含 context 和 eligibility flags。所有实验先应用
`evidence_common` 共同队列，并删除经质量审计不采用的
`spec_pattern_spearman_b`、`spec_pattern_SA_b`：

```bash
make train-cv-all \
  FEATURE_ROOT=/path/to/ms2-met-runs-08-08 \
  CV_OUTPUT_ROOT=/path/to/ms2-met-runs-08-08/spec_trainer/cv-evidence-all
```

`FEATURE_ROOT` 必须直接包含 15 个 `baseline_<dataset>_<fdr>/features.csv`。
运行时配置写到 `CV_OUTPUT_ROOT/configs/`，模型和结果分别写到
`CV_OUTPUT_ROOT/models/` 与 `CV_OUTPUT_ROOT/results/`；输入特征快照只读。
已有结果默认不会被覆盖；确认需要重跑时显式增加 `CV_OVERWRITE=1`。每个实验
使用独立日志，并保存 OOF 逐样本分数、cross-test 逐样本 ensemble 分数、
缺失模式、sequence 重叠和运行环境 provenance。

`evidence_all` 是 152 特征的完整证据基线。另提供预先冻结的 35 特征
`evidence_core`，去掉绝对丰度、碎片机会计数及大部分重复统计量：

```bash
make train-cv-core-all \
  FEATURE_ROOT=/path/to/ms2-met-runs-08-08 \
  CV_OUTPUT_ROOT=/path/to/cv-output
```

cross-test 的 ROC-AUC/error PR-AUC 使用外部 ensemble 连续分数。测试标签上
重新选择固定 FPR 阈值的结果只出现在
`retrospective_test_working_points`，明确标记为回顾性 oracle；可部署固定
判定使用每个成员模型各自 outer-OOF 校准的阈值，再进行多数投票，结果位于
`operating_points.fpr_{5,10}.external_ensemble.test_metrics`。若训练与测试
sequence 有重叠，该实验只能解释为采集条件 domain holdout，而不是未见肽段
泛化。

要区分“负样本增加确实提高分辨能力”和“仅因评估分母/样本构成改变而数值
变化”，使用固定 E20 测试实验。它先从 neg20 主表按 sequence 冻结一次 20%
测试集，再用完全相同的正确训练样本和折叠分别训练 M5、M10、M20：

```bash
make train-fixed-test-negpool-2da \
  PY=/home/verden/.conda/envs/jianyan/bin/python \
  FEATURE_ROOT=/path/to/ms2-met-runs-08-08 \
  FIXED_NEGPOOL_OUTPUT_ROOT=/path/to/output/fixed-negpool
```

确认 2da 后，在同一输出根目录继续运行
`make train-fixed-test-negpool-5da` 和 `make train-fixed-test-negpool-normal`；
若三套数据都尚未运行，则可直接使用 `make train-fixed-test-negpool-all`。程序会先验证
`E5 ⊂ E10 ⊂ E20`、三档正确样本完全一致、共享行的 152 个正式特征完全
一致；任何失败都会在训练前终止。主比较写入 `fixed_test_summary.csv`，三个
错误难度层的结果写入 `tier_summary.csv`，按 sequence 的 1000 次配对 cluster
bootstrap 写入 `paired_bootstrap.csv`。清单和固定折叠位于 `manifests/`。

三种采集条件合并训练、并从每个 `dataset × tier` 全局冻结约 20% 测试样本：

```bash
make train-fixed-test-negpool-combined \
  PY=/home/verden/.conda/envs/jianyan/bin/python \
  FEATURE_ROOT=/path/to/ms2-met-runs-08-08 \
  FIXED_NEGPOOL_OUTPUT_ROOT=/path/to/output/fixed-negpool
```

combined 模式先分别验证三套 E5/E10/E20，再合并各自 neg20 主表。切分和五折
均以全局 `sequence` 分组：一个 sequence 在 2da、5da、Normal 中的全部行只会
共同进入 train 或 test；分层变量为十二个 `dataset × {correct,T5,T5_10,
T10_20}` 组合。主结果为 pooled 指标，`domain_summary.csv` 同时给出各数据集
及等权 macro 指标，`domain_tier_summary.csv` 给出数据集内错误层结果。

### Evaluation convention / 评价指标口径

CSV 与模型为兼容既有数据，仍使用 `label=1` 表示正确鉴定、模型高分表示
更可信。所有对外评价指标统一将**错误鉴定作为阳性类**：

```text
error_truth = 1 - stored_label
error_score = 1 - trust_score
```

因此，假阳性（FP）是正确鉴定被误判为错误，假阴性（FN）是错误鉴定被
误判为正确；FPR 是正确鉴定的误报率，FNR 是错误鉴定的漏检率。结果 JSON
以 `error_identification_positive_v1` 标记该语义。内部 OOF 报告 `roc_auc`、
`error_pr_auc`、`fnr_at_fpr5` 和 `error_recall_at_fpr10`；cross-test 的固定
FPR 指标按上述 retrospective/locked 两种来源分开命名。缺少该标记的历史
JSON 使用旧口径，不能仅修改字段名称后与新结果混用。

依赖安装 / install deps: `pip install -r requirements.txt`（本机推荐用 conda 管理环境）。

---

## 关键配置 / Key config (`config.ini`)

| 键 / key | 说明 / description |
|---|---|
| `search_engine_type` | `0` 自定义 JSON / `1` DIA-NN / `2` AlphaDIA / `3` pFind |
| `feature_type` | `0` 同文件配对（陷阱库负例）/ `1` 轻重标双文件 |
| `labeling` | `silac`（默认）、`c13`/`13c`/`cheavy`、`n15`/`15n`/`nheavy` |
| `mass_tol_ppm` | 质量容差（ppm），缺省 `10` |
| `xic_cycle_window` | XIC 提取的周期半窗 / XIC half-window in cycles |
| `centroid_enabled` / `centroid_rel_threshold` | 加载 mzML 时是否质心化 + 阈值（推荐 `1e-3`） |
| `work_directory` | 工作目录（缺省 `./workspace`）；每个 baseline 可独立以避免并行写冲突 |
| `result_file` | 输出 CSV 路径 / output CSV path |

C13/N15 的 `isotope_correlation` 使用 `ideal_full_label_exact_mass_v2`：标记纯度与生物
掺入率均假设为 100%。输出列 `isotope_model` 记录该假设，支持的未修饰肽置
`isotope_model_valid=1`。该阶段不模拟不完全标记产生的 H-1/H-2 等低质量侧峰。

---

## 组件速查 / Components

| 子系统 / subsystem | 职责 / role | 文档 / docs |
|---|---|---|
| `entry` | 程序入口 `main.py` + 常量 / banner | [L2](docs/code/parts/entry/L2_role.md) |
| `spectrum` | DIA 数据 / XIC、PSM / 重标质量、结果解析 | [L2](docs/code/parts/spectrum/L2_role.md) |
| `workflows` | `PairFlow → single_work` 特征提取核心 | [L2](docs/code/parts/workflows/L2_role.md) |
| `manager` | 数据管理层（Pickle 持久化缓存） | [L2](docs/code/parts/manager/L2_role.md) |
| `tools` | `extract_common` / `eval_*` / `entrapment_classify` / `speclib_inspect` | [L2](docs/code/parts/tools/L2_role.md) |
| `spec_trainer` | 训练 / 评估分类器（lgb / xgb / sklearn） | [L2](docs/code/parts/spec_trainer/L2_role.md) |
| `speclib` | pFind 谱库二进制读取（独立模块） | [L1](docs/speclib/L1_overview.md) |

---

## 文档体系 / Documentation

分层文档（L1 全局 → L4 逐文件 API）/ layered docs (L1 overview → L4 per-file API):

- [`docs/code/L1_overview.md`](docs/code/L1_overview.md) — 全项目概览 / whole-project overview；
  各子系统细化见 `docs/code/parts/<子系统>/{L2_role, L3_details, L4_api}.md`。
- [`docs/speclib/L1_overview.md`](docs/speclib/L1_overview.md) — 谱库 reader 独立 L1-L4 文档。
- `docs/specs/` · `docs/superpowers/plans/` — 设计文档与实现计划 / design specs & implementation plans。

---

## 测试 / Tests

```bash
python -m pytest tests/ -q
```
