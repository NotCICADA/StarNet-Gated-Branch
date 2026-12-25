# StarNet 有界门控与第三分支删除实验

**课程提交版** · [讲稿与论文章节对应的复跑命令](docs/course.md) · 运行 `python -m evaluation.talk` 可离线复核。汇报第 8 页使用初期独立初始化数据，下方主表为公共初值对齐实验。可学习门控另列为单种子补充。

[English](README.md) · [完整复跑命令](docs/reproduce.md) · [实验记录索引](results/README.md) · [StarNet 原论文](https://arxiv.org/abs/2403.19967)

北京交通大学深度学习课程项目。我们参考 Ma 等人在 CVPR 2024 发表的 *Rewrite the Stars* 和[作者实现](https://github.com/ma-xu/Rewrite-the-Stars)，将星运算适配到 32×32 小图，研究**训练时多用一条分支，推理时删掉，能否留下精度收益**。下文均为本组验证集结果。

## 如何区分训练收益和推理收益

M 直接训练双分支。普通三分支 A 直接乘入第三个投影。我们在五个星块里将第三路改成有界门控 G，系数落在 0.5 到 1.5 之间。D 直接由训练后的 G 删除第三路投影，保留公共权重和批归一化（BN）统计量，无须另训。

```text
M    ReLU6(a(h)) × b(h)
A    ReLU6(a(h)) × b(h) × c(h)
G    ReLU6(a(h)) × b(h) × [1 + 0.5 tanh(c(h))]
D    ReLU6(a(h)) × b(h)    沿用 G 的公共权重
```

我们对齐 M、G 的公共层初值与训练随机序列。G−D 衡量同一份权重在推理时保留门控的影响，D−M 衡量删门后的模型与直接训练双分支的差距。

| 数据集 | M 原乘法 | G 保留门控 | D 删除门控 | G−D（百分点） | D−M（百分点） |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 92.65% | 92.43% | 92.32% | +0.11 | −0.33 |
| CIFAR-100 | 73.53% | 72.91% | 72.51% | +0.40 | −1.03 |

种子 42、43、44，第 200 轮 BF16 验证 Top-1，原始 BN。先逐种子求差再平均，见[配对结果与样本标准差](results/data/c100_pairs.csv)。

![两个数据集的逐种子配对差值](docs/cross_dataset.svg)

六个配对中，保留门控都比直接删除更准，直接训练双分支也都比删门更准。用增强后的训练图像[重新估计 BN](results/data_extra/bn_summary.csv) 后，D 相对 M 的平均差距分别缩小到 0.13 和 0.68 个百分点。删除效果受 BN 处理方式影响。每个数据集只有一次划分、三个种子，不能据此断言所有三分支方法都无效。

## 四项工作如何衔接

1. **复现星运算。** CIFAR-10 上，双分支乘法比同参数加法平均高 1.30 个百分点。输入、阶段步幅和分类头经过小图适配，精度只在本项目协议下比较。
2. **诊断异常并控制容量。** 普通三分支种子 43 第 115 轮有 1,149/5,000 张验证图的 BF16 分类输出非有限，[故障记录](results/data/r2_onset.csv)保留，缺失终轮不补零。有界门控只限制第三路的直接缩放。在[原始初始化实验](results/data/model_summary.csv)中，G 为 92.81%，等参数加宽版 W 为 92.75%，两者各有 2,127,690 个参数。该组 G 与上表的公共初值配对版使用不同初始化。
3. **分离训练和推理的贡献。** 上表是主实验。另有 BN 重估、第三路零初始化、逐步退出门控和跨数据集对照。[扰动实验](results/data_extra/verified.csv)中，G 在 12 个设置中的 3 个设置下均值同时领先 M、W，分别为高斯噪声 σ=0.05、遮挡面积 25%、高斯模糊 σ=1.5。不同种子表现有差异。
4. **部署与逐图误差。** 单独选用原始训练的种子 42 验证最佳权重做 FP32 部署。删门改变了 61 张图的预测，27 张由对变错，18 张由错变对。两台 CPU 上单线程单图 P95 分别从 3.211 降至 2.401 毫秒、从 3.669 降至 2.651 毫秒。[分轮计时](results/data/latency.csv)仅代表相应设备和测试环境。

## 快速核验

使用 Python 3.11。前两项数据检查只需标准库，无需显卡、数据集或权重。

```bash
git clone https://github.com/NotCICADA/StarNet-Gated-Branch.git
cd StarNet-Gated-Branch
python -m evaluation.audit
python -m evaluation.errors
python -m pip install -r requirements.txt
python -m unittest tests.test_models -v
python -m evaluation.cross_dataset
python -m training.queue paired
```

最后一条命令仅列出公共初值对照的六次训练。实际运行需加 `--run`。完整步骤见[复跑指南](docs/reproduce.md)，包括短测、训练、验证、删门、BN 重估、逐层诊断、绘图及 ONNX 部署。

模型在 `models/`，训练与划分在 `training/`，诊断与扰动在 `experiments/`，统计和绘图在 `evaluation/`，推理和测速在 `deployment/`。[结果目录](results/)保存课程实验的脱敏 CSV 和校验清单。重跑输出写入独立目录，硬件和软件变化可能带来差异。

本仓库提供整理后的复现源码和历史数据表，不附带原始图片、模型权重、本地环境或个人工作文件。可通过脚本获取[官方 CIFAR 数据](https://www.cs.toronto.edu/~kriz/cifar.html)。代码许可和来源见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
