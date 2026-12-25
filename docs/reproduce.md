# Reproduce the StarNet study · 复跑指南

[Course edition · 汇报数据与可学习门控](course.md)

Run the commands from the repository root. Use a fresh output directory for every run. The archived [CSV files](../results/README.md) stay separate from local reruns. Paths use forward slashes and work in PowerShell. Do not use Python's `-O` flag because some checks rely on assertions.

## 1. Audit without a GPU · 离线核验

```bash
python -m evaluation.audit
python -m evaluation.errors
```

Python 3.11 suffices for these two commands. Expect 5,000 distinct validation IDs, 61 changes, 27 losses, 18 gains and 16 changes between incorrect labels. These are predictions from the original deployment study. The audit checks file hashes and selected numerical identities. It does not reconstruct the original checkpoints.

## 2. Environment and data · 环境与数据

Use a new Python 3.11 environment. Activate it using the appropriate line below.

```bash
python -m venv .venv
# Windows PowerShell
.venv/Scripts/Activate.ps1
# Linux or macOS
# source .venv/bin/activate
```

For the CUDA 12.1 training environment install the matching PyTorch wheels first. Omit this first line for a local CPU-only check.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m unittest tests.test_models -v
```

Use trusted [CIFAR Python archives](https://www.cs.toronto.edu/~kriz/cifar.html) in `data/cifar-10-python.tar.gz` and `data/cifar-100-python.tar.gz`, or use `--download` with training. Keep the archives compressed. The loader verifies the archives and reads only training members. Only the training split enters normalization and BN refresh. For alternative storage, pass `--data PATH` to commands that read images.

## 3. CPU smoke test · 小样本跑通

```bash
python train.py --arm M --matched --device cpu --smoke --download --out runs/smoke/M42
python train.py --arm G --matched --device cpu --smoke --download --out runs/smoke/G42
python evaluate.py runs/smoke/G42/last.pt --device cpu --variant D --out runs/smoke/D.json
python -m deployment.prepare runs/smoke/M42/best.pt runs/smoke/G42/best.pt --out runs/smoke/cpu
python -m evaluation.examples
python -m deployment.infer runs/smoke/cpu/D.onnx runs/cat.png
python -m deployment.benchmark runs/smoke/cpu smoke
```

These commands use 32 training and 32 validation examples per model for a one-step check. Ignore their accuracy and timing. Smoke tests do not qualify for the formal tables.

## 4. Full experiments · 正式训练

Both datasets use a stratified 45,000/5,000 split of the official training set, split seed 2026, and seeds 42, 43 and 44. We reserve 500 or 50 images per class on CIFAR-10 or CIFAR-100, respectively. The recipe uses random crop and horizontal flip, 200 epochs, batch 128, SGD with initial LR 0.1, momentum 0.9, weight decay 0.0005, cosine schedule over 200 epochs, smoothing 0.1 and native CUDA BF16. Use one GPU. Hardware and software can affect numerical trajectories.

```bash
python -m training.queue paired
python -m training.queue paired --run --download
python -m evaluation.paired runs/paired
```

The first command previews the six jobs. The second executes them sequentially. The third verifies the matching epoch, learning rate and RNG traces, then prints per-seed G−D and D−M gaps in percentage points, their means and sample standard deviations. Use a separate `--root` to retain previous runs. A single equivalent job is:

```bash
python train.py --arm G --seed 42 --matched --snapshots --download --out runs/single/G42
```

Additional groups, each run separately as needed:

```bash
python -m training.queue original --run --download
python -m training.queue depth --run --download
python -m training.queue controls --run --download
python -m training.queue c100 --run --download
python -m evaluation.paired runs/c100
```

| Group | Arms and initialization |
|---|---|
| original | M multiplication, S addition, A raw triple, B ECA, AB both, G gate, W wider double, R CIFAR ResNet-18. G uses its original initialization. |
| depth | S4-32 and S4-8 adapt S4 to CIFAR-10 with different total strides. |
| paired | Shared tensors copied from M to G. The gate starts with independent third projections. |
| controls | Z starts with zero third projections. P uses the G schedule through epoch 100 and decreases the gate strength linearly to zero at 180. |
| c100 | M, G, A and W with 100 classes. The CIFAR-100 builder handles compatible initial tensors. |

Each job creates `metrics.json`, validation-selected `best.pt` and the latest complete epoch `last.pt`. The latter includes optimizer, scheduler and random state. The public runner starts fresh. It refuses to overwrite existing runs and does not resume automatically. Keep any `failure.json` and `failure.pt`. Count only complete epoch-200 results in paired comparisons. Report the number of valid pairs. In particular, original A43 has no epoch-200 observation.

## 5. Branch removal, BN and diagnostics · 删门与诊断

```bash
python evaluate.py runs/paired/G42/last.pt --variant full --bn native --out runs/G42.json
python evaluate.py runs/paired/G42/last.pt --variant D --bn native --out runs/D42.json
python evaluate.py runs/paired/G42/last.pt --variant D --bn new3 --out runs/D42_refresh.json
python evaluate.py runs/original/G42/best.pt --device cpu --variant early --out runs/early.json
python evaluate.py runs/original/G42/best.pt --device cpu --variant late --out runs/late.json
python -m experiments.diagnose runs/original/A43/preval115.pt --out runs/onset.json
python -m experiments.robustness runs/paired/G42/last.pt --out runs/robust_G42.csv
```

Repeat with each seed and a new output name. For the matched BN comparison evaluate M and G with `--variant full` and G again with `--variant D`. Repeat under `runs/c100`. Select `native` for stored BN, `raw` for unaugmented inputs, or `new3` for three independent augmented views (2027–2029). Average views within seed before aggregating paired gaps. Early keeps blocks 1–2 gated, late keeps 3–5. The primary comparison uses epoch 200 with native BN.

A checkpoints immediately before validation at epochs 114 and 115 allow first-nonfinite tracing if the run reaches these epochs. BF16 replay requires a compatible GPU. Compare with FP32 using identical weights. The observed failure is specific to the original run. For the CPU FP32 corruption study repeat the last command for matched M, matched G and original W at epoch 200. Keep all twelve conditions.

## 6. Deployment · 部署与逐图核验

```bash
python -m deployment.prepare runs/original/M42/best.pt runs/original/G42/best.pt --out runs/cpu
python -m evaluation.errors runs/cpu/predictions.csv
python -m evaluation.examples
python -m deployment.infer runs/cpu/D.onnx runs/cat.png
python -m deployment.benchmark runs/cpu timing1
```

Review `runs/cpu/export.json` before timing. Check PyTorch versus ONNX predictions and logit differences. Investigate accuracy gaps of 0.2 points or more. Stop training before timing. Each of four rotations starts a separate single-thread process per model with 100 warmups and 1,000 timed images. The batch-one interval spans in-memory RGB preprocessing through class prediction. Compute pooled P50/P95 over 4,000 requests. This reproduces the three-model protocol. The archived Intel run included additional models.

## 7. Figures · 论文绘图

```bash
python -m evaluation.figures
python -m evaluation.controls
python -m evaluation.cross_dataset
```

Read the outputs in `results/figures/`. For the image examples, run `python -m evaluation.examples` before drawing the figures. The plot scripts read archived tables. To plot a new experiment, prepare tables with matching schemas in a separate working copy. Keep the original checksum manifest with the original data.
