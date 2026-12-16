# Merlin × HilbertMamba 瓣膜基础模型

3D CTA 主动脉瓣下游任务（5 点 landmark、主动脉根/钙化分割）的基础模型实验。
编码器为 **Merlin I3ResNet（CNN）+ HilbertMamba（3D Hilbert 曲线 + Bi-Mamba）双分支**，
先在 2786 例无标注 CTA 上做自监督预训练，再在 420 例 huaxi GT 上做 3 折下游微调。

## 当前结论（2026-12-16）

1. **当前最优是 E3-O3-HP**：O3（O2a + 三向 Hilbert 扫描 + FUE）+ `enc_lr=3e-5` + `wd=1e-4`，
   3 折 **2.62 ± 0.06 mm / SDR@5 0.929**；默认 O3 为 2.64 ± 0.12 / 0.924。
   只比单分支 E3-M-SS / E3-SS 的 **2.67** 好 0.05 mm，仍在折间噪声内。
2. **双分支没有稳定超过单分支**：E3-SS = E3-M-SS = 2.67；SimSiam 比 SimMIM 好 0.35 mm（3.02→2.67）；
   Hilbert-only ≈ 4.9 mm，明显弱。
3. **优化路线全部为负**（均不如 O3）：
   - O1 参数恢复：3.03（3 折）
   - O2a / O2b 多尺度融合：2.78 / 2.82（3 折）
   - O4a attention：3.765（fold0）；O4b Mamba-2：2.837（fold0）
   - O5 六向 Hilbert：2.846（fold0）
   - O6 O3 + SimSiam 继续预训练：2.74（3 折）
   - R1 coord L1 + EMD：4.340（fold0）；R2 ROI heatmap refiner：3.895（fold0）
   - R3 5 点几何 refiner：2.788（fold0）；R4 120mm ROI 裁剪：2.73（3 折）
4. **代码已回退到 O3 状态**（git `11a83f6`）：O4/O5/O6/R1–R4 的代码与脚本已移除，
   仅保留实验记录；当前可用模型参数为 `--o3 --fusion multi`。
   最佳下游配方为 **`--enc-lr 3e-5 --wd 1e-4`**（E3-O3-HP）。
5. ▶ **E4 分割运行中**（O3 编码器；root 3 折 → calc 3 折；root fold0 `logs/20261216_224428` 起跑），
   之后 E5–E7。
6. ✅ **O3 超参数 Round 1/2 完成**：
   - Round1（fold0）：`wd=1e-4` 2.707、`enc_lr=3e-5` 2.712（默认 O3 fold0 2.741）；
   - Round2 组合 `enc_lr=3e-5 + wd=1e-4` **3 折 2.62 ± 0.06 / SDR@5 0.929**
     （2.654 / 2.663 / 2.557；fold1/2 已补完）；
   - lr 1e-4/4e-4、wing 1.0、aug-strong 均变差。详见 EXPERIMENT_LOG §7.6 / `logs/hp_runs.tsv`。
7. **消融计划已准备**（EXPERIMENT_LOG §7.8）：P0 为 E3-M-SS-HP（单分支）、E3-SS-HP（bottleneck）、
   E3-O2a-HP（无 tri/FUE）；P1 为 FUE / 三向扫描 / SimMIM 目标；P2 为 O1 容量对照。

## SOTA 对比（landmark，3 折均值）

### 对比模型（scratch / 单分支基线）

| ID | 模型 | 参数量 | MRE (mm) | SDR@5 | 说明 |
|---|---|---|---|---|---|
| E0 | SegResNetDS scratch | — | 3.23 ± 1.53 | 0.932 | 归档分母 |
| E2 | Merlin release | 124.9M | 2.89 ± 0.38 | 0.924 | 单分支对照 |
| B1 | BasicUNet3D scratch | 5.7M | 3.59 ± 1.38 | 0.913 | 小 CNN 下界 |
| B2 | SegResNet3D scratch | 4.7M | 4.07 ± 3.00 | 0.922 | fold0 异常 |
| B3 | UNETR3D scratch（未调参） | 10.9M | 9.03 ± 3.49 | 0.813 | 弱基线 |
| B4 | Merlin scratch | 124.9M | 3.40 ± 0.38 | 0.894 | 架构对照 |
| B5 | Dual scratch | 126.8M | 3.22 ± 0.62 | 0.888 | 架构对照 |

### E3 系列（预训练目标 × 分支）

| ID | 模型 / 预训练 | 参数量 | MRE (mm) | SDR@5 | 备注 |
|---|---|---|---|---|---|
| E3-M | Merlin + SimMIM | 124.9M | 2.78 ± 0.32 | 0.923 | 归档 E3b |
| E3-M-SS | Merlin + SimSiam | 124.9M | 2.67 ± 0.21 | 0.926 | 归档 E3c |
| E3 | Dual + SimMIM | 126.8M | 3.02 ± 0.17 | 0.913 | 新双分支 |
| E3-SS | Dual + SimSiam | 126.8M | 2.67 ± 0.18 | 0.914 | 双分支对照 |
| E3-H | Hilbert-only + SimMIM | 2.5M | 4.83 ± 0.19 | 0.642 | 分支下界 |
| E3-H-SS | Hilbert-only + SimSiam | 2.5M | 4.94 ± 0.11 | 0.647 | 分支下界 |
| **E3-O3-HP** | **Dual（multi-fusion + 三向 Hilbert + FUE）+ SimSiam，`enc_lr=3e-5`、`wd=1e-4`** | **126.97M** | **2.62 ± 0.06** | **0.929** | **最终模型** |

注：MRE / SDR@5 为 3 折均值；所有模型同折、同 420 例、同评估协议。`E3-M` / `E3-M-SS` 为旧单分支归档，只作 E3 因子对照。

### 优化探索（未入选最终模型，3 折）

| ID | 改动 | MRE (mm) | SDR@5 |
|---|---|---|---|
| O1 | Hilbert 48/96/192/384 + SimSiam | 3.03 ± 0.21 | 0.904 |
| O2a | multi-gated 融合 | 2.78 ± 0.06 | 0.918 |
| O2b | O1 dims + multi-gated 融合 | 2.82 ± 0.11 | 0.914 |
| O3 | O2a + 三向 Hilbert + FUE（默认配方） | 2.64 ± 0.12 | 0.924 |
| O6 | O3 + SimSiam 继续预训练 | 2.74 ± 0.30 | 0.917 |
| R4 | O3 + 120mm ROI 裁剪后再走 Hilbert | 2.73 ± 0.13 | 0.907 |

单折筛选（未补折）：O4a 3.765、O4b 2.837、O5 2.846、R1 4.340、R2 3.895、R3 2.788（均为 fold0）。

归档分割：root 整卷 Dice 0.948，calc 滑窗 Dice 0.687（E4 O3 在跑）。

## 环境

服务器 Linux + 单卡 RTX PRO 6000 Blackwell（96 GB）：

```bash
conda activate mamba-merlin
# python 3.12, torch 2.9.1+cu128, monai 1.6.2
# mamba_ssm 1.0.1（SegMamba Bi-Mamba v3）+ causal-conv1d，已编译 sm_120
```

数据路径通过环境变量覆盖：

```bash
export VALVE_RELEASE=/media/dell/.../valve_release_v1_20261113
export VALVE_WORK=~/program/CTA-Foudation-model/work/prep   # 420 下游 + 2786 预训练
```

默认 `VALVE_WORK` 指向旧仓库的 `work/prep`，新代码仓库只放代码。

## 目录

```
valve_prep/                 数据处理（index / localize / crop / targets / split）
valve_train/
├── merlin_net.py           Merlin I3ResNet + 解码器；dual / scratch / multi 融合 / O3
├── hilbert_mamba.py        HilbertMamba 编码器；HilbertUNet（Hilbert-only）
├── ssl.py                  SimMIM / SimSiam 自监督
├── train.py                landmark 热图训练
├── seg.py                  root / calc 分割
└── data.py / losses.py
Merlin/                    Merlin 官方代码与 release checkpoint
run_ssl.sh                 run_train.sh                 run_seg.sh
logs/                      runs（gitignored）
EXPERIMENT_LOG.md          当前实验日志
docs/                      归档日志
```

## 快速开始

```bash
# 预训练
bash run_ssl.sh                    # E3 双分支 SimMIM
bash run_ssl.sh --objective simsiam  # E3-SS 双分支 SimSiam
ARCH=hilbert bash run_ssl.sh       # E3-H
ARCH=hilbert bash run_ssl.sh --objective simsiam  # E3-H-SS

# 下游 landmark：E3-O3-HP（当前最优配方）
bash run_train.sh --grid merlin --fold 0 --arch dual --adabn --fusion multi --o3 \
  --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth \
  --enc-lr 3e-5 --wd 1e-4

# 下游分割：O3 编码器
bash run_seg.sh --target root --arch dual --adabn --fusion multi --o3 \
  --merlin-ckpt logs/20261208_235341/encoder_dual.pth
bash run_seg.sh --target calc --arch dual --adabn --fusion multi --o3 \
  --merlin-ckpt logs/20261208_235341/encoder_dual.pth \
  --patch 64,64,32 --w-bce 0.1 --sw --val-interval 20
```

基线/架构对照用 `ARCH=` 覆盖：`segresnet`、`basicunet`、`segresnet_plain`、
`unetr`、`merlin_scratch`、`dual_scratch`。

每次 run 的产物在 `logs/<YYYYmmdd_HHMMSS>/`（`log.csv`、`best.pth`、`last.pth`、TensorBoard），
实时 stdout 统一写仓库根目录 `out.log`；顺序/并发 driver 在每折结束时复制到对应 run 目录的 `stdout.log`。
`logs/` 不提交 git。
