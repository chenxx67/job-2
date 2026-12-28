# 标签噪声与神经网络分类鲁棒性：Digits 实验

课程大作业方向 B。使用 scikit-learn 内置的公开手写数字数据，全部训练在 CPU 上完成。

## 一键复现

Python 3.11 或更高版本（原实验 Python 3.14.6）。在项目目录运行：

    python -m pip install -r requirements.txt
    python experiment.py --out results
    python analyze.py --results results

训练集、验证集、测试集固定分层划分为 1078/359/360。种子 11、23、37；噪声率 0%、10%、20%、30%；CE 基线及 L2、Dropout、标签平滑三种训练策略。唯一扰动为训练标签随机替换。按验证集准确率优先、交叉熵次优保存检查点。所有训练使用同一预算。测试数据始终保持原始标签。

## 文件说明

- experiment.py：加载数据、划分、噪声生成、NumPy MLP、Adam、验证选模与测试。
- analyze.py：核验逐样本输出与指标一致性，计算均值、样本标准差、配对差异并绘图。
- results/split.csv：每条记录的真实标签与集合归属（sample_id 为加载顺序的零基索引）。
- results/noise_map.csv：每个种子和噪声水平被替换的标签明细。
- results/runs.csv：48 次运行指标和耗时，accuracy、macro_f1 为 0–1 比例。
- results/history.csv：2400 条验证学习曲线记录。
- results/predictions.csv：17280 条测试预测及最大 Softmax 概率。
- results/recall.csv：逐类别召回率。
- results/summary.csv：分组平均值及样本标准差（n=3）。
- results/paired.csv：策略相对 CE 的准确率差（百分点）。
- results/confusion_ce30.csv、failure_cases.csv：30% 噪声下 CE 的失败案例。
- results/*.png：实验图，英文坐标与报告中文说明对应。
- results/metadata.json：软件版本、运行配置、计算时间。

## 数据来源及许可

数据为 scikit-learn 的 load_digits（源自 UCI Optical Recognition of Handwritten Digits）：https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html 。原始数据由库提供，无需自行下载或上传数据文件。此项目不重新分发原始数据集。

## 发布代码

公开代码仓库：https://github.com/chenxx67/job-2

克隆仓库后，在项目目录按上文“一键复现”运行即可；仓库内已包含代码、依赖说明和 `results/` 中的完整结果文件，不依赖未公开的外部文件。

## AI 使用

使用 ChatGPT/Codex 协助研究设计、实现和调试、数据汇总、图表与报告 drafting。所有实验数值来自随附程序的真实运行，报告结论可由 CSV 复查。学生提交前请复现并熟悉核心代码与指标解释。
