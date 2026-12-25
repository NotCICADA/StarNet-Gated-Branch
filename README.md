# StarNet Gated Branch

**Course edition** · [Evidence map and commands](docs/course.md) · Run `python -m evaluation.talk` offline. Slide 8 uses the original initialization. The table below uses matched initial weights. Learned strengths are a separate single-seed follow-up.

[中文说明](README_CN.md) · [Reproduction guide](docs/reproduce.md) · [Evidence index](results/README.md) · [Original paper](https://arxiv.org/abs/2403.19967)

**Can a third branch help during training if we remove it at inference?** This course project at Beijing Jiaotong University studies that question on CIFAR-10 and CIFAR-100. It builds on [Rewrite the Stars](https://github.com/ma-xu/Rewrite-the-Stars) (Ma et al., CVPR 2024). We adapt the architecture to 32×32 inputs. All numbers below come from our validation splits.

## Main experiment

**M** trains a two-branch StarNet. **G** adds a bounded gate to each of five blocks. For **D**, we physically remove the third projections from the trained G and keep the shared parameters and batch normalization (BN) buffers. D has no separate training run.

```text
M    ReLU6(a(h)) × b(h)
A    ReLU6(a(h)) × b(h) × c(h)
G    ReLU6(a(h)) × b(h) × [1 + 0.5 tanh(c(h))]
D    ReLU6(a(h)) × b(h)  using the weights learned in G
```

The main experiment pairs M and G by seed and shared initial weights. G−D measures what the gate contributes at prediction time. D−M asks whether training with a gate leaves a better two-branch model.

| Dataset | M | G | D | G−D | D−M |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 92.65% | 92.43% | 92.32% | +0.11 pp | −0.33 pp |
| CIFAR-100 | 73.53% | 72.91% | 72.51% | +0.40 pp | −1.03 pp |

Means over seeds 42–44, epoch 200, BF16, original BN. Differences are paired percentage points calculated before rounding. [Per-seed results and sample standard deviations](results/data/c100_pairs.csv).

![Paired accuracy contrasts across the two datasets](docs/cross_dataset.svg)

Keeping the gate beat immediate removal in all six pairs. Direct two-branch training also beat removal in all six. Refreshing BN from augmented training data reduced the mean D−M deficit to 0.13 and 0.68 points respectively ([BN controls](results/data_extra/bn_summary.csv)). The findings depend on the BN protocol. Three seeds and a single split per dataset limit generalization.

## Supporting experiments

- **Reproduction and capacity.** On CIFAR-10 multiplication beat addition by 1.30 points on average. In the [original initialization study](results/data/model_summary.csv), G reached 92.81% and a width-matched two-branch control W reached 92.75%. Both have 2,127,690 parameters. G in that study had different initial shared weights from the paired experiment above.
- **Numerical stability.** A multiplies by the raw third projection. In seed 43, 1,149 of 5,000 validation examples had nonfinite BF16 outputs at epoch 115. [The failed run](results/data/r2_onset.csv) has no final accuracy. Bounding the direct scale to [0.5, 1.5] removes one source of amplification. It cannot guarantee finite activations throughout the network.
- **Robustness.** G had higher mean accuracy than both M and W in 3 of [12 perturbation settings](results/data_extra/verified.csv) on CIFAR-10. These were Gaussian noise σ=0.05, a 25% square mask and Gaussian blur σ=1.5. Results varied by seed.
- **Deployment.** With a separate validation-best G checkpoint, deletion changed 61 predictions, losing 27 correct answers and gaining 18. On two CPUs, batch-one single-thread pooled P95 fell from 3.211 to 2.401 ms and from 3.669 to 2.651 ms. [Hardware and trial details](results/data/latency.csv). These FP32 runs use their own checkpoints.

## Quick start

Use Python 3.11. The first two checks need only the standard library. For GPU training see the [installation and replay commands](docs/reproduce.md).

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

The last command prints six commands. Add `--run` to launch the queue. The [guide](docs/reproduce.md) includes a short CPU check, model training, gate removal, BN recalibration, fault tracing, ONNX inference, timing and plots.

## Repository

| Directory | Contents |
|---|---|
| [models](models/) and [training](training/) | CIFAR backbones, matched initialization, structural deletion, input pipeline and schedules |
| [experiments](experiments/) | First nonfinite activations and corruption tests |
| [evaluation](evaluation/) | Paired estimates, per-image errors, consistency checks and paper figures |
| [deployment](deployment/) | ONNX export, FP32 comparison, inference and latency measurement |
| [results](results/) | Curated CSV evidence and checksums from the original course runs |

This repository is a portable release of the course implementation. The archived data and a fresh training run are separate evidence sources. Hardware and library versions can change the outcome. We exclude original images, local environments, checkpoints and personal working files. Obtain the [official CIFAR archives](https://www.cs.toronto.edu/~kriz/cifar.html) through the data loader or manually.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for licensing and upstream attribution.
