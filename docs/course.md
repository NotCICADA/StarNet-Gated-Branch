# 课程论文与讲稿版的数据对应关系

在 StarNet-Gated-Branch 目录运行下列命令。第一条使用 Python 3.11 标准库核对归档材料，无需下载数据集或训练。模型测试和绘图需要安装 requirements.txt 中的依赖。环境和其他训练命令见[复跑指南](reproduce.md)。

~~~powershell
python -m evaluation.talk
python -m evaluation.errors
python -m unittest discover -v
python -m evaluation.figures
python -m evaluation.contrasts
python -m evaluation.cross_dataset
~~~

绘图输出到 results/figures。按论文顺序使用 design.pdf、failure.pdf、contrasts.pdf、cross_dataset.pdf、latency.pdf。最后两张分别来自 evaluation.cross_dataset 和 evaluation.figures。

| 位置 | 证据文件，路径从 results/ 起算 | 关键区别 |
|---|---|---|
| 汇报第 2–4 页、论文第 3 节与表 1 | data/architecture.csv、s4.csv、experiment_master.csv、paired_comparison.csv | S 只把乘法改成加法，M 保留原双分支。 |
| 汇报第 5–6 页、图 2 | data/r2_onset.csv、intervention.csv、model_summary.csv | 普通三分支 A43 第 115 轮中止。前 114 轮计入损失异常统计，终轮精度留空。 |
| 汇报第 7–8 页、表 1、图 3 左 | talk/independent.csv、talk/original_by_id.csv、data/experiment_master.csv | 初期 CIFAR-10 各模型按自身顺序初始化。G 92.81%，D 92.75%，W 92.75%，M 92.65%。 |
| 图 3 右、表 2、图 4 | data/paired.csv、talk/matched_by_id.csv、data/states.csv、data/c100_pairs.csv、data_extra/bn_summary.csv | 公共初值对齐。CIFAR-10 的 G 92.43%，D 92.32%。表 2 保留原 BN。 |
| 汇报第 9 页、图 5 | data/stage_ids.csv、device_pairs.csv、latency.csv | 初期种子 42 的最佳权重，M 为第 193 轮，G 为第 186 轮。CPU FP32，P95 按 4,000 次计时汇总。 |
| 表 3、讨论 | talk/trajectory.csv、gate_activity.csv、predictions.csv、pairs.csv、crosscheck.json | 可学习门控只做了对齐初值的种子 42。L 为可学习版，LD 为其删门版。 |
| 鲁棒性 | data_extra/verified.csv | 在 12 种扰动强度中仅 3 种条件下 G 的平均准确率同时优于 M、W。 |

## 训练与删门

以下命令仅供重新训练时使用。课程提交时已附统计和逐图预测，无须执行这些命令核验现有结果。正式复跑需要原生 BF16 的 CUDA 设备与 CIFAR-10 官方 Python 数据包。放置方式见复跑指南。模型版本、框架和设备会影响结果。

~~~powershell
python train.py --arm G --seed 42 --out runs/original/G42
python evaluate.py runs/original/G42/last.pt --variant D --bn native --out runs/original/D42.json
python train.py --arm G --matched --seed 42 --out runs/paired/G42
python train.py --arm L --matched --seed 42 --out runs/learned/L42
python evaluate.py runs/learned/L42/last.pt --variant full --out runs/learned/full.json
python evaluate.py runs/learned/L42/last.pt --variant no_1 --out runs/learned/no_1.json
python evaluate.py runs/learned/L42/last.pt --variant D --out runs/learned/LD.json
~~~

对固定门控的原始实验与公共初值对照分别以 42、43、44 为种子。上面给出 42 的示例，勿覆盖已有输出。M、S、A、W 使用对应的 --arm 代号。L 由对齐的 G 构建，五个 theta 从 0 开始，alpha 为 sigmoid(theta)，取值独立。no_1 到 no_5 分别删除一个门控，D 删除全部门控。默认不微调，也不重估 BN。部分删除时保留下来的可学习系数与其权重一同复制。

## 源码版本

基础版本为 [aeeb3d0](https://github.com/NotCICADA/StarNet-Gated-Branch/commit/aeeb3d0d3c201a0231f7cf80d7aaa899b2ddbb63)。该版已覆盖主要训练、历史故障诊断、固定门控和部署评估，缺少初期删门结果的独立逐图对账、可学习门控和任意单块删除入口。课程提交版补齐这些功能，并新增测试和图 3 绘图脚本。原有的多种子队列没有增加可学习门控任务。

这些脚本按统一接口移植。归档 JSON 中的哈希标识当时的原始文件，和移植后的脚本分开管理。results/SHA256SUMS 校验随附数据文件。原始训练权重、数据集、个人目录及 Git 元数据不随包分发。归档核验能重算指标，重新生成权重需要另行训练。
