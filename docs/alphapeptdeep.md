# 用 AlphaPeptDeep 预测 MS2 强度

在 [config.ini](../config.ini) 中选择预测来源，主流程沿用 `python main.py --configpath config.ini`。先确认 `[input]` 的 raw 文件与鉴定报告属于同一批次，且名称对应。示例文件中的数据路径需要按实际输入修改。

## 选择预测来源

| `[speclib] source` | 所需输入 | 省略 `y1_policy` 时 |
|---|---|---|
| `alphapeptdeep` | 候选前体、仪器、NCE 和本地预训练权重 | `drop` |
| `ppred` | 原有 `speclib_dir`、`speclib_fasta`、`speclib_mod` | `keep` |
| `none` | 关闭预测，即使配置了旧谱库路径也不加载 | 不适用 |

旧 INI 未写 `source` 时沿用历史行为。有非空 `speclib_dir` 就查 pPred 库，否则关闭预测。两种模式均无需安装 AlphaPeptDeep。使用 AlphaPeptDeep 时忽略旧谱库路径。

```ini
[general]
feature_type = 0

[speclib]
source = alphapeptdeep
pred_top_k = 6
# y1_policy = drop

[alphapeptdeep]
instrument = QE
nce = 27.0
cache_dir = ./workspace/alphapeptdeep
# python_executable = ~/.venvs/ms2-apd/bin/python
# model_zip = ~/peptdeep/pretrained_models/pretrained_models_v3.zip
```

当前 HeLa 2 Da、5 Da 和 Normal DIA 的 21 个文件均抽查到 Q Exactive HF、HCD、NCE 27。新数据按实际方法填写仪器和 NCE，同一份 INI 的所有 raw 共用这两个参数。不同条件请分开运行并设置不同的 `result_file`。程序不从窗宽推断能量，也不对每条鉴定调参。

- 仅支持 `feature_type = 0`、`model = generic` 和 `fragmentation = HCD`。仪器组可填 `QE`、`Lumos`、`timsTOF`、`SciexTOF`、`ThermoTOF`，别名见 [prediction_config.py](../workflows/prediction_config.py)。可编码的仪器组不代表已验证相应采集方法。NCE 填归一化碰撞能量，范围为大于 0、至多 100。不要直接填 eV 或阶梯能量。
- 支持标准氨基酸、显式标注的 C 烷基化（UniMod 4）和 M 氧化（UniMod 35）。未知修饰会终止预测，并指出肽段和位点。原有同位素标记模式对修饰的限制仍然生效。
- `drop` 在挑选前 K 个碎片前，同时移除预测特征分支中实测和预测的各电荷 y1。`half` 将两侧 y1 强度各乘 0.5，`keep` 保留原值。独立实测特征与原始预测缓存均不受影响。

## 安装预测环境

以下命令用于 Linux CPU。只需为使用 AlphaPeptDeep 的任务安装一次。主程序继续使用项目原环境。

```bash
python3.11 -m venv "$HOME/.venvs/ms2-apd"
export MS2_MET_APD_PYTHON="$HOME/.venvs/ms2-apd/bin/python"
"$MS2_MET_APD_PYTHON" -m pip install 'torch==2.5.1+cpu' --index-url https://download.pytorch.org/whl/cpu
"$MS2_MET_APD_PYTHON" -m pip install -r requirements-alphapeptdeep.txt
```

从 [官方模型发布页](https://github.com/MannLabs/alphapeptdeep/releases/tag/pre-trained-models) 获取 `pretrained_models_v3.zip`，原样保存到 `~/peptdeep/pretrained_models/`，或在 INI 中指定 `model_zip`。本项目在运行前校验压缩包，SHA-256 为 `345cb24154843ad320181b6feaeaf6e7a284d88f1b52dfe9648e0aa5d594b958`。缺失或不匹配会报错。预测解释器依次取 INI 的 `python_executable`、环境变量 `MS2_MET_APD_PYTHON`、主程序的 Python。新终端中需要重新设置环境变量或使用 INI。

## 提取、训练和无标签打分

1. 主程序在分发 XIC 任务前，按肽段、定位修饰和前体电荷去重。独立 CPU 进程仅预测未缓存的前体，保存 b/y 离子 1+、2+ 的完整强度。模型、仪器、NCE 或编码方式变化会使用不同的 SQLite 缓存。修改 y1 策略或 Top K 可复用缓存，仍需重算特征。
2. 在日志查看缓存命中和新增预测数。特征表中的 `has_lib_pred` 表示预测覆盖。请将 CSV 和同名的 `.extraction_audit.json` 一起保留。其中的 `prediction` 记录实际参数。使用预测列的 CV 训练会检查输入是否一致，并把设置写入训练摘要的 `experiment.prediction`。
3. 使用 [无标签打分入口](identification-scoring.md) 时，采用与训练一致的预测来源、仪器、NCE、y1 和峰筛选设置。切换到 AlphaPeptDeep 后，使用预测列的旧 pPred 分类器需要在已有参考数据上重新训练并校准。程序不会自动替换分类器或沿用不匹配的阈值。只使用独立实测特征的模型不受此项检查影响。
4. 新批次生成预测无需正确性标签或参考谱库。计算轻重标实测特征仍需配对实验数据。无标签批次可以检查覆盖率和缺失率，无法据此确认实际误报率或错误检出率。

Phase 2 的可选预测通道还需启用 `prediction.include`，其独立实测通道保留原值。

## pPred 修饰匹配

示例 INI 将 `ppred_mod_mapping` 设为 `unimod`。选择 pPred 后，程序把鉴定结果的零基位点转换为库中的一基位点，并从当前库的 `modification.ini` 按名称读取 Carbamidomethyl[C] 和 Oxidation[M] 的实际编号。无法映射的修饰记为未命中，绝不退回未修饰肽。该选项不影响 AlphaPeptDeep 和关闭预测的模式。

复现旧结果时使用 `ppred_mod_mapping = legacy`。未写该选项的历史 INI 继续使用原始键。两种模式的特征覆盖可能不同，程序会拒绝将一种模式的分类器用于另一种模式。

## 配套校验与旧数据

- 默认要求含预测特征的训练、增广、外部测试和打分 CSV 都保留同名审计文件。审计保存 CSV 的 SHA-256、预测设置、标记方式、质量误差、XIC 窗口及质心化设置。文件内容变动后需重新提取或通过配套导出脚本生成新的审计。训练配置只从训练输入确定，测试数据仅用于校验。
- 只有确认历史数据来自原 pPred 且保留 y1 时，才可为没有预测记录的旧输入显式声明原始提取 INI。在训练 YAML 的 `data.legacy_ppred_ini` 中填写路径，打分用 `--legacy-ppred-ini /path/to/original.ini`。已有的冲突记录不会被覆盖。缺少摘要或提取参数的早期 AlphaPeptDeep 试跑表应重新提取并训练。
- 打分复用训练摘要中的样本资格规则。`evidence_common` 要求预测命中，`evidence_observed` 不要求预测命中。未满足条件的行保留在表内，`score_status` 标明原因，分数和投票为空。必需的资格列缺失或规则与训练记录不符时停止。
- `pred_top_k` 必须是正整数。信号系数和存在阈值必须是有限的非负数。关闭预测时忽略这三个参数。AlphaPeptDeep 入口会拒绝无法解析的 DIA-NN、AlphaDIA 和 pFind 修饰。已转换的 JSON 需要上游保留原始修饰信息。

## 复核接入结果

执行 `python -m pytest -q tests/test_alphapeptdeep.py` 可以在没有权重的环境测试参数解析、切点和修饰映射、缓存、y1 处理以及训练和打分的一致性。端到端训练测试需要 LightGBM。
