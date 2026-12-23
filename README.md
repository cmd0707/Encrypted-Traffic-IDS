# HIKARI2021 加密流量恶意检测

加密通信限制了依赖明文载荷的检测。本项目使用 HIKARI2021 的单流统计特征进行 **Benign / Attack 二分类**，不解密载荷；保留历史 Keras 与 PyTorch MLP 基线，并提供无预处理泄漏的模块化 Attention-BiLSTM、加权 BCE / Focal Loss 及 HistGradientBoostingClassifier（HGB）对照。

## 1. 运行环境与数据

已验证环境为 Conda `ids_env`，不需要重新安装 TensorFlow 或新增依赖。

| 项目 | 已验证版本 / 配置 |
|---|---|
| Python | 3.10.22 |
| PyTorch | 2.5.1+cu121 |
| scikit-learn | 1.7.2 |
| NumPy / pandas | 2.2.6 / 2.3.3 |
| 设备 | CUDA，NVIDIA GeForce RTX 4060 Laptop GPU；代码支持 CPU |
| 本地解释器 | `D:/miniconda3/envs/ids_env/python.exe` |
| 数据文件 | `data/ALLFLOWMETER_HIKARI2021.csv` |
| 随机种子 | 42 |

本地 CSV 为 **555,278 行 × 88 列**，类别列是 `traffic_category`，`Label` 已只有 0 / 1（Background 已属 0）。代码映射 `{0: 0, 1: 1, 2: 0}`，Attack 为正类 1。

删除 `Unnamed: 0.1`、`Unnamed: 0`、`uid`、`originh`、`responh` 后去重，移除 30,527 行；再排除 `Label` 与类别列，得到 **81 维数值流量特征**。

| 分区 | Benign | Attack | 总数 |
|---|---:|---:|---:|
| 原始数据 | 517,582 | 37,696 | 555,278 |
| 清洗后 | 487,223 | 37,528 | 524,751 |
| fit | 311,822 | 24,018 | 335,840 |
| validation | 77,956 | 6,004 | 83,960 |
| test | 97,445 | 7,506 | 104,951 |

数据来源：[HIKARI-2021](https://zenodo.org/records/5199540)。复现必须使用与原实验 SHA-256 一致的本地 CSV，不能仅凭文件名判断一致性。

## 2. 无泄漏模块化架构

```text
清洗、去重后的数据
  → 80% / 20% 分层 outer-train / test
  → outer-train 再分层取 20% 作 validation
  → 仅 fit 拟合中位数（如需要）、MinMaxScaler、ANOVA SelectKBest(k=30)
  → validation / test 只 transform，不参与预处理拟合
  → Attention-BiLSTM 训练；按 validation macro F1 选择 checkpoint
  → 固定 0.5 阈值测试，保存权重、预测与结果
```

最终 fit / validation / test 占清洗后数据约 64% / 16% / 20%。`k=30` 在模块化实验中固定，不使用测试集搜索特征数；选中特征及顺序保存在 `models/attention_bilstm_no_leakage/selected_features.json`。

模型将 30 个特征组成伪序列，经过两层 BiLSTM（128 / 64）、BatchNorm、4 头自注意力、残差 LayerNorm、平均池化和全连接 logit 输出；**不是跨多条流的真实时间序列模型，也不是 Keras 权重转换**。

| 模块 | 职责 |
|---|---|
| `src/data.py` | 清洗、分层切分、fit-only 预处理、原始 CSV 行号保存 |
| `src/model.py` | PyTorch Attention-BiLSTM，390,913 个参数 |
| `src/losses.py` | 加权 BCE 与二分类 Focal Loss |
| `src/metrics.py` | macro 与 Attack 指标、混淆矩阵 |
| `src/train.py` | 训练、验证选模、保存与重载测试；拒绝覆盖非空实验目录 |
| `src/evaluate.py` | 只读重载评估，核对 CSV / checkpoint 指纹、行号、预测及 MLP 记录 |
| `src/diagnose_bottleneck.py` | 原始行号核验、误报溯源、30 / 81 维 HGB 对照；拒绝覆盖已有 summary |
| `src/tests.py`、`src/test_diagnose_bottleneck.py` | 预处理隔离、模型 / 损失、复现、禁止覆盖、特征排除与阈值搜索测试 |

神经网络使用 Adam（lr=0.001）、batch=1024、最多 20 epochs、patience=5、梯度裁剪 5，不做 SMOTEENN。BCE 正类权重为 12.982846；Focal 使用 alpha=0.928484、gamma=2。

HGB 两组复用已保存的 fit / validation / test：30 维组只调用已保存 scaler / ANOVA 的 transform，81 维组直接使用原数值特征。均以 fit 训练、显式 validation 早停，`class_weight='balanced'`、lr=0.1、max_iter=200、max_leaf_nodes=31、L2=1；两组均完成 200 轮。

## 3. Exp-1 至 Exp-5b 完整实验对比

所有指标为测试集上的 0–1 数值，保留四位小数。R / F1 macro 为两类等权平均，P / R / F1 Attack 单独针对正类。PR-AUC 统一指 **Average Precision（AP）**，不是梯形积分面积；AP 与决策阈值无关。

| 实验 | 模型 / 特征 | 阈值 | Accuracy | R macro | F1 macro | P Attack | R Attack | F1 Attack | AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp-1（历史） | Keras Attention-BiLSTM / 30维 + SMOTEENN | 0.5 | 0.8541 | 0.8657 | 0.6893 | 0.3142 | 0.8792 | 0.4630 | — |
| Exp-2（历史） | PyTorch MLP / 30维 + 加权BCE | 0.5 | 0.8522 | 0.9194 | 0.7024 | 0.3258 | 0.9977 | 0.4912 | — |
| Exp-3 | Attention-BiLSTM / 30维 + 加权BCE | 0.5 | 0.8517 | 0.9167 | 0.7012 | 0.3245 | 0.9924 | 0.4891 | 0.4231 |
| Exp-4 | Attention-BiLSTM / 30维 + Focal | 0.5 | 0.8617 | 0.8934 | 0.7052 | 0.3330 | 0.9303 | 0.4904 | 0.3978 |
| Exp-5a | HGB / 30维 ANOVA | 0.5 | 0.8582 | 0.9210 | 0.7091 | 0.3347 | 0.9941 | 0.5008 | 0.4584 |
| Exp-5a | HGB / 30维 ANOVA | 0.828895（验证选） | 0.9117 | 0.7903 | 0.7319 | 0.4233 | 0.6487 | 0.5123 | 0.4584 |
| Exp-5b | HGB / 81维纯流量 | 0.5 | 0.8664 | 0.9250 | 0.7190 | 0.3480 | 0.9933 | 0.5154 | 0.4688 |
| Exp-5b | HGB / 81维纯流量 | 0.815625（验证选） | 0.9106 | 0.8337 | 0.7469 | 0.4280 | 0.7439 | 0.5434 | 0.4688 |

**比较边界与来源：**

- Exp-1 来自 `notebook.ipynb` 保留的历史 TensorFlow 输出及原 README 混淆矩阵；当前 `ids_env` 未重载评估 `models/best_binary_model.keras`。Exp-2 来自 `data/binary_baseline_results.json`。两者均在切分前拟合缩放 / ANOVA，存在预处理泄漏风险，仅作历史参照，不能当作严格无泄漏对照。
- Exp-3 / 4 来自 `data/attention_bilstm_no_leakage/{bce,focal}_results.json`；AP 从对应已保存 `*_test_predictions.npz` 只读计算。Exp-1 / 2 没有可核验的已保存概率记录，AP 不填补。
- Exp-5a / 5b 来自 `data/bottleneck_diagnosis/summary.json`。阈值在 **validation 全部唯一概率上最大化 Attack F1**，同分取最大阈值；表内阈值仅展示六位小数，实际测试使用 JSON 完整值 0.8288948195325117 / 0.8156252455904139。validation 最优 Attack F1 分别为 0.5181 / 0.5476，未用 test 选阈值。
- 神经网络预测规则是 `probability > threshold`，HGB 为 `probability >= threshold`。Exp-3 至 5b 复用同一无泄漏切分。

混淆矩阵统一为 `[[TN, FP], [FN, TP]]`，行是真值、列是预测，类别顺序为 Benign / Attack。

| 实验 / 阈值 | 混淆矩阵 |
|---|---|
| Exp-1 / 0.5（历史） | `[[83043, 14402], [907, 6599]]` |
| Exp-2 / 0.5（历史） | `[[81949, 15496], [17, 7489]]` |
| Exp-3 / 0.5 | `[[81941, 15504], [57, 7449]]` |
| Exp-4 / 0.5 | `[[83457, 13988], [523, 6983]]` |
| Exp-5a / 0.5 | `[[82612, 14833], [44, 7462]]` |
| Exp-5a / 验证选阈值 | `[[90812, 6633], [2637, 4869]]` |
| Exp-5b / 0.5 | `[[83475, 13970], [50, 7456]]` |
| Exp-5b / 验证选阈值 | `[[89982, 7463], [1922, 5584]]` |

## 4. 核心结论与局限

### 训练震荡与损失对照

训练 loss 下降不等于验证检测质量稳定：BCE 的 validation macro F1 在 0.4780–0.7006 间波动，第 9 / 10 / 13 轮分别为 0.5404 / 0.7006 / 0.5495；最佳第 10 轮，训练第 15 轮早停。Focal 的对应范围为 0.5174–0.7050，最佳第 17 轮，共完成 20 轮。应使用验证最优 checkpoint，而非最后一轮或训练 Accuracy。

Focal 提高 Accuracy / macro F1，但 Attack Recall 从 0.9924 降至 0.9303，Attack F1 仍约 0.49，AP 反而从 0.4231 降至 0.3978。换损失未改善排序质量；阈值只改变 Precision / Recall 权衡，不会提高 AP，不能单靠 Focal 或调阈值解决瓶颈。

### 误报溯源：94.03% 来自 Benign

`split_indices.npz` 和 BCE 预测中的 `row_indices` 是**清洗前原始 CSV 的零基数据记录行号，不含表头**，不是去重后连续位置，也不是 `Unnamed` 列值。已核对切分、预测顺序与标签，错位数为 0。

| 原始 traffic_category | 测试集数量 | BCE 误报数 | 类内误报率 |
|---|---:|---:|---:|
| Benign | 66,381 | 14,579 | 21.96% |
| Background | 31,064 | 925 | 2.98% |

BCE 共 15,504 条误报，原始 `Label` **全部为 0**；14,579 / 15,504 = **94.03%** 来自 Benign，5.97% 来自 Background。因此误报并非主要由 Background 合并造成。94.03% 是误报来源占比，不是 Benign 类内误报率。完整测试类别 / Label 分布见诊断 summary。

### 81 维 HGB 破壁与单流特征 AP 边界

81 维组实际排除了 `Label`、`traffic_category`、`Unnamed: 0.1`、`Unnamed: 0`、`uid`、`originh`、`responh`；保留端口 `originp` / `responp` 作为流量字段，不含 IP / UID / 行号。完整特征名及排除原因已记录在 summary。

验证选阈值后，81 维 HGB 的 **Attack F1=0.5434、Precision=0.4280、Recall=0.7439、AP=0.4688**；相对 30 维 HGB，Attack F1 增加约 0.0311、AP 增加约 0.0104，提示 30 维单变量 ANOVA 可能丢失部分判别信息，但全量特征带来的改善仍有限，未形成明显突破。

**0.4688 是目前已测单流统计特征方案的最好 AP，不是理论上限或已证明的数据集固有上限。** 结果提示当前特征下攻击与正常流的排序区分仍有限，但仅有单种子、有限模型 / 参数对照，不能排除进一步调优或其他表征的收益，也不能据此断言标签错误。当前“无泄漏”仅指预处理拟合与验证 / 测试隔离，不代表时间、主机或采集环境外推已得到验证。

测试集 Attack 占比约 7.15%（无技能 AP 参照约 0.0715）；全预测 Benign 的 Accuracy 已约 92.85%，却没有攻击召回，因此不能只用 Accuracy 判优。

## 5. 测试与评估复现

以下命令从仓库根目录执行；先激活现有环境，也可直接用上面的本地解释器路径替代 `python`。

```bash
conda activate ids_env
python -m src.tests
python -m unittest src.tests src.test_diagnose_bottleneck -v
python -m src.evaluate --losses bce focal
```

主模块 7 项测试，加上诊断测试共 11 项。测试使用临时数据与目录，不覆盖真实实验文件；如需避免生成字节码缓存，可给 `python` 加 `-B`。

`src.evaluate` 只读重载保存的 scaler / ANOVA 与两组 checkpoint，执行 transform，不重新拟合预处理器、不训练；核验 CSV / 权重 SHA-256、测试行号与标签、保存预测及指标，以及 MLP 记录指纹。

**复现前提：** Git 不包含 CSV 和 `*.npz`，需从本地实验备份取得原 CSV、`split_indices.npz`、`bce_test_predictions.npz`、`focal_test_predictions.npz`，以及已保存模型 / 预处理文件。评估脚本读取 `preprocessing_results.json` 中训练时的绝对 `data_path`；移动仓库后需在该记录路径提供同指纹 CSV，不能为复现覆盖原 JSON 或重新切分替代原索引。

下列仅是**独立实验副本的首次运行入口**，不是当前仓库的恢复 / 覆盖命令：

```bash
python -m src.train --losses bce focal --epochs 20 --batch-size 1024 --patience 5
python -m src.diagnose_bottleneck --max-iter 200 --threads 6 --seed 42
```

训练要求神经网络结果 / 模型目录不存在或为空，且历史 MLP 记录已就位；诊断要求保存的神经网络切分 / 预测齐全且诊断 summary 尚不存在。当前目录已有全部结果，两条命令会主动拒绝覆盖；复现新训练请使用独立副本，不删除或改写当前成果。HGB 仅保存诊断 JSON，没有可重载的 HGB checkpoint。

## 6. 仓库成果与 Git 管理

- 历史记录：`notebook.ipynb`、`models/best_binary_model.keras`、`models/baseline_binary_mlp.pt`、`data/binary_baseline_results.json`。
- 无泄漏模型：`models/attention_bilstm_no_leakage/` 下的 `bce.pt`、`focal.pt`、`preprocessing.joblib`、`selected_features.json`。
- 无泄漏结果：`data/attention_bilstm_no_leakage/*.json`（预处理、BCE、Focal、综合对比）。
- 诊断结果：`data/bottleneck_diagnosis/summary.json`，包含误报溯源、两组 HGB 指标、特征策略与 35 个受保护文件的 SHA-256 核验。

| 权重 | 实际大小 |
|---|---:|
| `models/attention_bilstm_no_leakage/bce.pt` | 1,576,030 字节，约 1.5030 MiB |
| `models/attention_bilstm_no_leakage/focal.pt` | 1,576,214 字节，约 1.5032 MiB |

两份权重可直接由常规 Git 跟踪，无需因体积改用 Git LFS。根目录 `.gitignore` 忽略 `.ipynb_checkpoints/`、`__pycache__/`、`*.docx`、`*.csv`、全部 `*.npz` 及根目录临时图片 `eda_overview.png` / `feature_importance.png`；`assets/` 中已有展示图保留。

`data/` 采用白名单：仅允许 `binary_baseline_results.json`、`attention_bilstm_no_leakage/*.json`、`bottleneck_diagnosis/summary.json` 被正常 Git 跟踪，其余数据 / 中间文件保持本地。忽略规则不删除现有文件，也不会自动移除已经跟踪的文件。
