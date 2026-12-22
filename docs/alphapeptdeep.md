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
3. 对无标签样本打分时，采用与训练一致的预测来源、仪器、NCE、y1 和峰筛选设置。切换到 AlphaPeptDeep 后，使用预测列的旧 pPred 分类器需要在已有参考数据上重新训练并校准。请勿沿用不匹配的阈值。只使用独立实测特征的模型不受此项检查影响。
4. 新批次生成预测无需正确性标签或参考谱库。计算轻重标实测特征仍需配对实验数据。无标签批次可以检查覆盖率和缺失率，无法据此确认实际误报率或错误检出率。

Phase 2 的可选预测通道还需启用 `prediction.include`，其独立实测通道保留原值。

## 复核接入结果

执行 `python -m pytest -q tests/test_alphapeptdeep.py` 可以在没有权重的环境测试参数解析、切点和修饰映射、缓存、y1 处理以及训练和预测参数的一致性。训练测试需要 LightGBM。
