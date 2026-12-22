# 搜索结果可信度打分

`tools/score_identifications.py` 将现有架构接成：

```text
DIA-NN / pFind-DIA 结果（q ≤ 0.01）+ 代谢标记 DIA 原始谱图
    → 现有 PairFlow 提取特征（显式无标签模式）
    → 冻结的 CV LightGBM 模型
    → 逐条可信度、各 OOF 工作点的可疑标记、按 run 汇总
```

不重新训练，不更改原始 q-value。可先使用已有特征快速打分，也可从搜索结果开始执行。

使用预测特征时请同时保留 CSV 和同名的 `.extraction_audit.json`。模型会核对预测、实测条件和训练资格，详细规则见[预测配置指南](alphapeptdeep.md)。未达到训练资格的行在 `score_status` 中标注原因，分数和投票留空。

## Make 入口

从已有特征打分：

```bash
make score-identifications \
  SCORE_FEATURES=/data/features.csv \
  SCORE_TRAINING_SUMMARY=/data/model.cv_summary.json
```

从 DIA-NN 搜索结果提取并打分：

```bash
make score-diann \
  SCORE_REPORT=/data/diann/report.parquet \
  SCORE_EXTRACTION_CONFIG=/data/extraction.ini \
  SCORE_TRAINING_SUMMARY=/data/model.cv_summary.json
```

pFind-DIA 使用 `make score-pfind`，变量相同。默认输出目录分别为
`runs/score-identifications`、`runs/score-diann`、`runs/score-pfind`。
可用 `SCORE_OUTPUT_DIR` 覆盖。可选 `SCORE_NOMINAL_FDR=0.01`（默认）和
`SCORE_TRUTH_COLUMN=independent_label`。各入口复用现有 `PY`，例如
`PY=/home/verden/.conda/envs/jianyan/bin/python`。

`make score-test` 运行打分、Make 调用及相关语义/提取完整性测试。
`make help` 列出上述入口。缺少必需变量时会先明确报错，不启动训练或提取。

## 从真实搜索结果运行

使用安装了项目依赖的 Python。现有提取 INI 提供 raw_path、labeling、质量容差、
XIC 和谱库配置；模型需要的特征必须与训练时一致。相对路径按启动工作目录解释，
建议从仓库根目录运行。raw 文件名必须与 DIA-NN `Run` / pFind raw 标题一致。

```bash
python tools/score_identifications.py \
  --engine diann \
  --report /data/diann/report.parquet \
  --extraction-config /data/extraction.ini \
  --training-summary /data/trained_model.cv_summary.json \
  --output-dir runs/score_diann
```

pFind-DIA 使用 `--engine pfind --report /data/pfind/results`，输入可为 `.qry.res`
文件或目录。DIA-NN 当前沿用项目的 parquet 读取器，不支持直接输入 TSV。
可用 `--nominal-fdr 0.01` 指定引擎的原始 q-value 筛选上限。

提取配置会复制到输出目录并设置 `feature_type=0`、`inference_mode=true`。
该模式不生成 `label`，不会把“引擎接受”当作真实正确标签。原训练提取模式仍要求
`positive` / `negative` 标签。重标超出采集范围的行保留，打分时标记为未检验。
C13/N15 不支持的修饰仍由原有 `modified_psm_policy` 拒绝或显式过滤，并保存审计。

本入口仍需要模型所依赖的标记实验及谱图；普通未标记数据不能凭空产生轻重标证据。
包含 `search_diann_*` 等外接特征的模型需要先在特征 CSV 中准备对应列；提取路径不会
自动调用这些实验专用的特征扩展工具。缺少模型特征时明确报错。

## 复用已有特征

```bash
python tools/score_identifications.py \
  --features /data/features.csv \
  --training-summary /data/trained_model.cv_summary.json \
  --output-dir runs/score_existing
```

必须包含 `q_value` 和模型文件记录的所有特征列。列按模型名字重排，缺失列报错，
原有 NaN 保留给 LightGBM 的缺失分支。带 `.PARTIAL_INCOMPLETE` 的提取结果拒绝读取。
CSV 应来自单一引擎的目标结果；这个模式不会重新识别 decoy 或混合引擎来源。
已有 CSV 若预先过滤过某些行，汇总分母只代表该 CSV，不代表引擎完整报告。

## 模型和阈值

输入为当前 `cv_train.py` 输出的 summary 及其 `.foldN.txt` 文件。
summary 必须有 `metric_semantics=error_identification_positive_v1`，并包含每个成员
自己的 `calibration_operating_points`。旧模型缺少这些记录时需要重新运行当前训练流程。
相对模型路径优先按仓库布局解析，也支持 summary 所在目录；有歧义则报错。
不要手工替换 summary 中的模型文件；输出记录实际读取文件的 SHA256，供复核。

- `trust_score`：成员原生可信度的平均值，越大越可信。
- `error_score = 1 - trust_score`：用于排序，越大越可疑。
- `fpr_1/5/10_error_vote_fraction`：每个成员以自己的 outer-OOF 错误分数阈值投票。
- `fpr_1/5/10_suspicious`：投票比例 ≥ 0.5，与当前 `cv_train` 判定规则一致；偶数
  成员平票时标为可疑。实际输出使用模型 artifact 中可用的工作点。

不会把 pooled OOF 单模型阈值用于平均分数。外部标签不参与阈值选择。
成员训练校准 FPR 不保证投票后的外部 FPR。分数尚不能直接解释为校准的 PEP 或 q-value。

## 输出和论文解释

- `scored_identifications.csv`：保留输入列，添加分数、状态、投票和可疑标记。
  未检验结果的分数和标记留空，不应算作通过验证。
- `scoring_summary.json`：原始输入数量、q 阈值保留数量、可打分/未检验数量、
  各工作点可疑比例、与标称 FDR 的描述性差值、按 run 汇总和文件来源。
  从 raw 开始运行时还包含化学过滤和提取审计。
- `features.csv`、`extraction.ini` 和提取审计：仅从 raw 开始时产生。
- `engine_identifications.csv`：从搜索报告开始时，保存读取器接受且过 q 阈值的
  原始候选身份，在化学过滤之前生成，供比较入口恢复未提取的鉴定及分母。
  读取器未解析成功的原始报告行仍需查日志，不能由此文件恢复。

新输出的 summary 同时记录打分 CSV 的 SHA-256 和模型特征列；比较入口验证
它们与当前文件、另一引擎的模型及阈值一致。旧打分结果缺这些字段时，从已有
推理特征重新打分即可；只有缺失化学过滤前候选身份时才需要重新从报告运行。

运行开始会生成 `scoring_summary.json.PARTIAL_INCOMPLETE`，只有逐条 CSV 和汇总 JSON
都发布成功后才删除。若该标记存在，本次运行未完成，目录中的旧结果或部分结果不能作为
本次完成结果使用。输入文件与输出路径重合（包括符号链接别名）会被拒绝，避免覆盖输入。

统计单位为输入鉴定行，不自动合并为唯一 peptide、precursor 或 protein；比较必须匹配
搜索引擎 q-value 对应的层级。原始读取器还会过滤 decoy、无效/无法解析的行；化学审计的
`n_input_psms` 是读取器成功接受的 PSM 数，不是完整搜索报告行数。读取器的解析损失需查看日志。

**可疑鉴定比例不是实测 FDR。** 例如真实错误比例为 π，模型外部 FPR 为 α、错误检出率
为 β 时，预期可疑比例为 `α × (1 − π) + β × π`。即使没有错误，FPR=5% 的模型也可能
标记约 5% 正确结果。可疑比例与 1% 的差值仅用于描述两种判定之间的差异。
这里的 FPR 是正确 ID 的误报率，搜索引擎 FDR 是保留集合中的错误比例，两者分母不同。

建议报告为：“引擎在 q≤1% 下保留 N 条结果，本方法在可检验的 M 条中标记 K 条可疑，
另有 N−M 条未检验。”如果要论证“实际错误率超过 1%”，需要独立同位素证据、
entrapment 或其他可靠标签，并验证模型在该数据域的误报/漏报表现。
使用相同证据构造训练标签后再验证相同样本会造成循环论证，应冻结模型并留出独立样本。

若已有独立真值列，可加 `--truth-column independent_label`（1=正确，0=错误）。
报告调用 `cv_core.py`，在 `operating_points.*.external_ensemble.test_metrics` 下给出
TP/FP/FN/TN、FPR、FNR 等外部观察值；有两类真值时另给 ROC-AUC 和 error PR-AUC。
不提供真值时不输出这些指标，不将原 CSV 的 `label` 自动当成独立真值。

当前输出是独立检验分数。若以后希望与原始引擎分数融合并输出新的 1% FDR 集合，
需另建融合模型和独立校准流程；不能将本分数直接重命名为 q-value。
