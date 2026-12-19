# 银行电话营销中的泄漏识别、时序漂移与成本敏感决策

基于 UCI Bank Marketing 数据的端到端机器学习项目。目标是在**外呼之前**识别更可能认购定期存款的客户，并系统评估模型在时间漂移、类别不平衡、概率校准、成本敏感决策、保形预测、公平性与鲁棒性方面的表现。

> 项目报告：[report/银行电话营销机器学习项目报告.pdf](report/银行电话营销机器学习项目报告.pdf)  
> 代码仓库：https://github.com/lueg777/machine_learning_porject

## 核心结论（均来自真实运行结果）

- **严格按时间切分时，问题比随机切分难得多。** 预叫号特征 + 时序 64/16/20 切分下，测试 ROC-AUC 为 **0.6147**（按 dev 交叉验证选出的 Random Forest）。同样的特征改用随机 80/20 切分，AUC 升至 **0.8022**；加入在通话结束后才产生的 `duration` 后，随机切分 AUC 达 **0.9261**。这些数字说明随机切分和 `duration` 都会严重高估真实部署效果。
- **按 dev 交叉验证选出的模型，在测试集上不一定最好。** Random Forest 的 dev CV AUC 最高（0.6423），但测试集 AUC 最高的是 Logistic Regression（0.6396）；RF 的测试 AUC 为 0.6147，配对 bootstrap 显示 RF 比 LR 低 0.0249（95% CI [-0.0327, -0.0162]）。我们没有根据测试集重新选模型，因为那会构成测试集泄漏；报告如实呈现了这一反转。
- **时间漂移不仅是先验漂移，更是协变量漂移。** 测试期正例率从 dev 的 4.98% 上升到 31.58%；`pdays` 均值从 6.46 变为 111.01，`previous` 均值从 0.14 变为 1.63，`prev_success` 从 0.18% 变为 14.39%。这解释了为什么基于标签漂移假设的 EM 先验估计会失效：EM 从 dev 先验 0.0498 估计出测试先验 0.8479（真实值 0.3158），并让模型退化为“全部外呼”。
- **概率校准有改善，但仍不够。** RF 的 Brier 从 0.2744 降到 Platt 校准后的 0.2365，ECE 从 0.2461 降到 0.1604；但校准后的平均预测概率为 0.189，仍远低于测试期真实正例率 0.3158。即使使用真实测试先验的 oracle 校正，Brier 也只能到 0.2190。
- **固定成本阈值在漂移下会失效。** 在假设每单收益 100、每次外呼成本 20 的情景下，盈亏平衡概率为 0.20；测试期正例率 31.58% 高于 0.20，固定阈值策略容易退化为大规模外呼。按容量取分数最高的 30% 客户（2,713 人）时，精确率 0.411、召回率 0.390、提升倍数 1.301、利润 57,240。
- **保形预测的名义覆盖没有得到保证。** 由于校准集与测试集不满足交换性，LAC 在 α=0.05/0.10/0.20 下的测试覆盖分别为 0.943/0.848/0.497，明显偏离目标覆盖 0.95/0.90/0.80。CRC 的测试 FNR 虽然低于目标 α，但 α=0.05 时需要外呼 97.0% 的客户，实用价值有限。
- **解释性与公平性结果需要谨慎使用。** 随机森林的置换重要性由月份及其周期编码主导，LightGBM 的 SHAP 也把月份、年龄、婚姻状况、余额和 `pdays` 排在前面；这些变量与时间漂移高度相关，不能直接当成因果驱动因素。按容量 30% 的策略在年龄、职业等分组上的选择率和 TPR 存在明显差异，说明部署前需要进一步的公平性审计。

## 方法概览

1. **数据**：UCI Bank Marketing（`bank-full.csv`，45,211 行 × 17 列，正例 5,289，11.70%）。无缺失值，但多个类别特征用 `unknown` 编码缺失。数据按时间排序，覆盖 2008—2010 年。
2. **泄漏处理**：删除 `duration`。它只在通话结束后才知道，而项目的目标是在外呼前做决策。报告用消融实验量化了它带来的虚高。
3. **切分**：按原始时间顺序 64% dev / 16% calibration / 20% test；dev 上做 3 折分层交叉验证调参，calibration 再对半分，分别用于概率校准和保形/CRC 校准，测试集只在最后评估一次。
4. **特征**：在原始预叫号特征上构造月份周期编码、日期周期编码、余额对数、负余额标记、联系次数对数、`pdays` 缺失标记与截断/对数、未知值计数、历史成功标记等，共 21 个数值特征 + 9 个类别特征。
5. **模型**：Logistic Regression、Random Forest、HistGradientBoosting、XGBoost、LightGBM；统一使用标准化/独热编码的 sklearn Pipeline，小网格调参，固定随机种子。
6. **评估**：ROC-AUC、PR-AUC（average precision）、Brier、LogLoss、ECE/MCE、阈值指标、400 次 bootstrap 置信区间、配对 bootstrap 模型比较（400 次差异重采样）。
7. **决策与不确定性**：Platt/Isotonic 校准；基于 dev 先验的 EM 标签漂移估计；oracle 先验诊断；收益 100/成本 20 的成本敏感分析；固定阈值与容量约束（top-k）；LAC、Mondrian、weighted conformal；CRC-FNR 风险控制。
8. **诊断**：置换重要性、LightGBM SHAP、PDP、数值噪声/类别替换/缺失注入鲁棒性、KS/TV 漂移表、年龄/职业等分组公平性审计、四组泄漏与切分消融。

## 结果

### 模型对比（测试集，按 dev CV 排序）

| 模型 | dev CV AUC | 测试 AUC | 测试 PR-AUC | Brier | ECE | 测试平均预测概率 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6250 | **0.6396** | **0.4244** | 0.2756 | 0.2531 | 0.0668 |
| Random Forest | **0.6423** | 0.6147 | 0.3884 | 0.2744 | 0.2461 | 0.0698 |
| XGBoost | 0.6404 | 0.6125 | 0.3971 | **0.2374** | **0.1587** | 0.2043 |
| LightGBM | 0.6279 | 0.6050 | 0.4010 | 0.2696 | 0.2401 | 0.0991 |
| HistGradientBoosting | 0.6262 | 0.6045 | 0.4004 | 0.2737 | 0.2444 | 0.0829 |

- 测试期真实正例率：0.3158；PR-AUC 的随机基线约为 0.3158。
- `best_params`、调参网格和每模型拟合时间见 `results/tables/model_cv_summary.csv` 与 `results/tables/cv_results_*.csv`。
- 最终策略模型使用 dev CV 选出的 Random Forest（AUC 0.6147）；Logistic Regression 的测试 AUC 0.6396 是事后诊断，不用于重新选型。

### 泄漏与切分消融

| 设置 | 特征 | 切分 | 训练/测试量 | 测试正例率 | 测试 AUC | 测试 PR-AUC | Brier | ECE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| pre-call + temporal | 预叫号 | 时序 64/16/20 | 28,935 / 9,043 | 0.3158 | 0.6147 | 0.3884 | 0.2744 | 0.2461 |
| + duration + temporal | 预叫号 + duration | 时序 64/16/20 | 28,935 / 9,043 | 0.3158 | 0.7357 | 0.5083 | 0.2634 | 0.2469 |
| pre-call + random | 预叫号 | 分层随机 80/20 | 36,168 / 9,043 | 0.1170 | 0.8022 | 0.4594 | 0.0816 | 0.0198 |
| + duration + random | 预叫号 + duration | 分层随机 80/20 | 36,168 / 9,043 | 0.1170 | 0.9261 | 0.6118 | 0.0671 | 0.0417 |

`duration` 在时序切分下把 AUC 提高 0.1210，随机切分下提高 0.1239；随机切分本身把预叫号 AUC 抬高 0.1875。报告以此论证：**随机切分 + 后验特征会制造一个看起来很好、但部署时不可用的模型。**

### 校准、EM 与成本

- RF 校准：raw Brier 0.2744 / ECE 0.2461 → Platt 0.2365 / 0.1604 → Isotonic 0.2692 / 0.2055。
- EM：从 dev 先验 0.0498 出发，651 次迭代收敛到 0.8479；从 cal 半集先验出发的原始/Platt/Isotonic 变体分别收敛到 0.000001 / 0.7390 / 0.6816，均未恢复 0.3158。
- 成本阈值 0.20 下：raw 外呼 646 人、利润 13,880；Platt 外呼 2,481 人、利润 52,280；EM 外呼 9,043 人（全量）、利润 104,740；oracle raw 外呼 8,359 人、利润 108,020；oracle Platt 外呼 7,905 人、利润 108,300。
- 容量 30%：2,713 次外呼，TP 1,115 / FP 1,598 / FN 1,741，精确率 0.411、召回率 0.390、FNR 0.610、提升 1.301、利润 57,240。容量策略不依赖固定概率阈值，更适合漂移环境下的运营约束。

### 保形与 CRC

- LAC 测试覆盖（α=0.05/0.10/0.20）：0.943 / 0.848 / 0.497。
- Mondrian：0.841 / 0.785 / 0.676；Weighted(label-shift)：0.927 / 0.822 / 0.550。
- 所有方法均未达到 1−α 的名义覆盖；加权法使用了失败的 EM 先验，结果只能作为诊断。
- CRC-FNR：α=0.05/0.10/0.20/0.30 时，测试 FNR 为 0.015/0.028/0.067/0.123，但选择率高达 0.970/0.940/0.873/0.789。

### 漂移、鲁棒性、解释性、公平性

- 最大漂移：`pdays`（KS 0.446）、`previous`（KS 0.446）、`poutcome`（TV 0.446）、`unknown_count`（0.418）、`contact`（TV 0.413）、`month`（TV 0.389）。
- 扰动下 AUC 变化有限：30% 类别随机替换降到 0.598，0.5σ 数值高斯噪声降到 0.604，30% 数值缺失+中位数填充降到 0.608；ECE 始终在 0.242—0.246 附近，主要被先验漂移主导。
- 置换重要性 Top：month、month_num、month_sin、balance_log、balance、poutcome、age、marital；LightGBM SHAP Top：month_num、month_oct、age、marital_married、balance_log。月份有多个相关编码，重要性被分散，解释时需去相关检查。
- 公平性（top 30% 容量）：年龄组选择率差 0.291、DI 0.396、TPR 差 0.247；职业组选择率差 0.460、DI 0.230、TPR 差 0.313。这里是描述性审计，不构成法律意义上的歧视结论。

## 项目结构

```text
.
├─ data/
│  ├─ raw/
│  │  ├─ bank-full.csv          # UCI Bank Marketing 主数据
│  │  ├─ bank.csv               # 原始小样本（仅保留作为来源参考）
│  │  └─ bank-names.txt         # UCI 字段说明
│  └─ README.md                 # 数据来源与许可
├─ src/
│  ├─ config.py                 # 路径、特征列表、成本假设
│  ├─ data.py                   # 加载、特征工程、切分、Pipeline
│  ├─ models.py                 # 5 个模型与调参网格
│  ├─ metrics.py                # 指标、bootstrap、保形/CRC 工具
│  ├─ calibration.py            # Platt/Isotonic、先验调整、EM
│  ├─ plotting.py               # 中文字体与绘图风格
│  ├─ stage1_eda.py             # 数据审计与 EDA 图
│  ├─ stage2_train.py           # 交叉验证、训练、预测
│  └─ stage3_analysis.py        # 校准、决策、保形、公平、鲁棒、解释、消融
├─ scripts/
│  ├─ download_data.py          # 下载 UCI 数据（可离线）
│  └─ build_report.py           # 从 results 生成完整中文报告
├─ tests/                       # 11 个单元测试
├─ results/
│  ├─ tables/                   # 全部指标、校准、决策、公平、漂移、消融表
│  ├─ figures/                  # 报告与 README 使用的图
│  ├─ models/                   # 5 个 joblib 模型（本地生成，默认不提交）
│  └─ predictions/              # 测试/校准预测分数（可复算指标）
├─ report/
│  ├─ 银行电话营销机器学习项目报告.docx
│  └─ 银行电话营销机器学习项目报告.pdf
├─ requirements.txt
└─ README.md
```

## 复现

建议在独立虚拟环境中使用 Python 3.10+，本项目在 Python 3.13.2 上运行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python scripts/download_data.py
python -m src.stage1_eda
python -m src.stage2_train
python -m src.stage3_analysis
python -m unittest discover -s tests -v

# 可选：重新排版报告（需要 python-docx）
python scripts/build_report.py
```

Windows 沙箱或受限环境如遇 joblib 创建命名管道失败，可先设置 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`；本仓库的模型配置统一使用 `n_jobs=1`，避免依赖多进程池。

主要产物：

- `results/tables/report_summary.json`：报告用的机器可读摘要
- `results/tables/model_test_metrics.csv`：测试集指标与 bootstrap 区间
- `results/tables/leakage_ablation.csv`：泄漏/切分消融
- `results/tables/label_shift_em.csv`：EM 的源先验、估计先验、迭代与收敛记录
- `results/tables/policy_top30.csv`：容量 30% 策略
- `results/tables/conformal_table.csv`、`results/tables/crc_table.csv`
- `report/银行电话营销机器学习项目报告.pdf`：完整中文报告

## 数据来源与许可

- Moro, S., Cortez, P., & Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing*. Decision Support Systems, 62, 22–31. DOI: 10.1016/j.dss.2014.03.001.
- UCI Machine Learning Repository: [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- 数据许可：CC BY 4.0（详见 `data/README.md` 与 UCI 页面）。仓库保留 `bank-full.csv` 仅用于课程项目复现；再分发时请保留署名与许可说明。

## 已知限制

- 仅一个数据集、一个时间窗口；“时序漂移”结论不能自动推广到其他银行或市场。
- 收益 100 / 成本 20 是**假设情景**，不是数据提供方给出的真实财务参数；成本敏感结果应理解为机制演示，不是收益承诺。
- 测试期正例率高于 dev 与 cal，导致固定阈值和概率校准的有效性受限；这不是通过简单阈值搜索可以修复的。
- 模型选择严格遵循 dev CV；测试集上的 LR 领先只作为诊断，不用于重选模型。
- 保形覆盖 guarantee 依赖交换性，本项目的数据违反该假设，不能把观察到的覆盖当成部署保证。
- 公平性审计是描述性的，未估计因果效应，也未进行法律/合规判断。
- 解释性结果受相关特征和时间漂移影响，不能直接解释为因果效应。

## 引用

```bibtex
@article{moro2014bank,
  title   = {A Data-Driven Approach to Predict the Success of Bank Telemarketing},
  author  = {Moro, S{\'e}rgio and Cortez, Paulo and Rita, Paulo},
  journal = {Decision Support Systems},
  volume  = {62},
  pages   = {22--31},
  year    = {2014},
  doi     = {10.1016/j.dss.2014.03.001}
}
```
