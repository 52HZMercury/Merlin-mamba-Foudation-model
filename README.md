# Merlin × HilbertMamba 瓣膜基础模型

3D CTA 主动脉瓣下游任务（5 点 landmark、主动脉根/钙化分割）的基础模型实验。
编码器为 **Merlin I3ResNet（CNN）+ HilbertMamba（3D Hilbert 曲线 + Bi-Mamba）双分支**，
先在 2786 例无标注 CTA 上做自监督预训练，再在 420 例 huaxi GT 上做 3 折下游微调。

## 当前结论（2026-12-16）

1. **当前最优是 O3-HP**：O3（O2a + 三向 Hilbert 扫描 + FUE）+ `enc_lr=3e-5` + `wd=1e-4`，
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
   最佳下游配方为 **`--enc-lr 3e-5 --wd 1e-4`**（O3-HP）。
5. ▶ **E4 分割运行中**（O3 编码器；root 3 折 → calc 3 折；root fold0 `logs/20261216_224428` 起跑），
   之后 E5–E7。
6. ✅ **O3 超参数 Round 1/2 完成**：
   - Round1（fold0）：`wd=1e-4` 2.707、`enc_lr=3e-5` 2.712（默认 O3 fold0 2.741）；
   - Round2 组合 `enc_lr=3e-5 + wd=1e-4` **3 折 2.62 ± 0.06 / SDR@5 0.929**
     （2.654 / 2.663 / 2.557；fold1/2 已补完）；
   - lr 1e-4/4e-4、wing 1.0、aug-strong 均变差。详见 EXPERIMENT_LOG §7.6 / `logs/hp_runs.tsv`。

## 结果速览（landmark，3 折均值）

| 臂 | 初始化 / 模型 | MRE (mm) | SDR@5 |
|---|---|---|---|
| E0 | SegResNetDS scratch | 3.23 ± 1.53 | 0.932 |
| E2 | Merlin release | 2.89 ± 0.38 | 0.924 |
| E3-M | Merlin + SimMIM（归档 E3b） | 2.78 ± 0.32 | 0.923 |
| E3-M-SS | Merlin + SimSiam（归档 E3c） | 2.67 ± 0.21 | 0.926 |
| E3 | Dual + SimMIM（新） | 3.02 ± 0.17 | 0.913 |
| E3-SS | Dual + SimSiam（新） | 2.67 ± 0.18 | 0.914 |
| E3-H | Hilbert-only + SimMIM（新） | 4.83 ± 0.19 | 0.642 |
| E3-H-SS | Hilbert-only + SimSiam（新） | 4.94 ± 0.11 | 0.647 |
| O1 | Dual + Hilbert 48/96/192/384 + SimSiam | 3.03 ± 0.21 | 0.904 |
| O2a | E3-SS 编码器 + multi 融合（16/32/64/128） | 2.78 ± 0.06 | 0.918 |
| O2b | O1 编码器 + multi 融合（48/96/192/384） | 2.82 ± 0.11 | 0.914 |
| **O3-HP** | **O3 + `enc_lr=3e-5` + `wd=1e-4`** | **2.62 ± 0.06** | **0.929** |
| O3 | O2a + 三向 Hilbert 扫描 + FUE（默认配方） | 2.64 ± 0.12 | 0.924 |
| R4 | O3 + 120mm ROI 裁剪后再走 Hilbert | 2.73 ± 0.13 | 0.907 |
| O6 | O3 + SimSiam 继续预训练 | 2.74 ± 0.30 | 0.917 |
| B1 | BasicUNet3D scratch | 3.59 ± 1.38 | 0.913 |
| B2 | SegResNet3D scratch | 4.07 ± 3.00 | 0.922 |
| B3 | UNETR3D scratch（未调参） | 9.03 ± 3.49 | 0.813 |
| B4 | Merlin scratch | 3.40 ± 0.38 | 0.894 |
| B5 | Dual scratch | 3.22 ± 0.62 | 0.888 |

单折筛选（未补折）：O4a 3.765、O4b 2.837、O5 2.846、R1 4.340、R2 3.895、R3 2.788（均为 fold0）。
O3 超参数：Round1（fold0）`wd=1e-4` 2.707、`enc_lr=3e-5` 2.712；Round2 组合 **3 折 2.62 ± 0.06 / SDR@5 0.929**（O3-HP）。
归档分割：root 整卷 Dice 0.948，calc 滑窗 Dice 0.687。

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

# 下游 landmark：O3-HP（当前最优配方）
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
