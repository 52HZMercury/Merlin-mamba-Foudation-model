# Merlin × HilbertMamba 瓣膜基础模型

3D CTA 主动脉瓣下游任务（5 点 landmark、主动脉根/钙化分割）的基础模型实验。
编码器为 **Merlin I3ResNet（CNN）+ HilbertMamba（3D Hilbert 曲线 + Bi-Mamba）双分支**，
先在 2786 例无标注 CTA 上做自监督预训练，再在 420 例 huaxi GT 上做 3 折下游微调。

## 当前结论（2026-12-23）

1. **最终模型 E3-O3-HP**：O3（O2a + 三向 Hilbert 扫描 + FUE）+ `enc_lr=3e-5` + `wd=1e-4`，
   3 折 **2.62 ± 0.06 mm / SDR@5 0.929**；比最强对比基线 E2（2.89 / 0.924）好 0.27 mm。
   相对调优过程中间工程 E3-M-SS / E3-SS（2.67）好 0.05 mm，后者不列入 SOTA 表。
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
5. ✅ **E4 分割完成（2026-12-17，O3 编码器）**：root 3 折 **0.9486 ± 0.004**（基线 0.948，持平）；
   calc 3 折 **0.6104 ± 0.140**（fold0 0.4151 异常塌缩，fold1 0.7341，fold2 0.6820；未超基线 0.687）。
   分割对比模型候选参见 EXPERIMENT_LOG §7.9；E5–E7 已取消（2026-12-21）。
6. ✅ **O3 超参数 Round 1/2 完成**：
   - Round1（fold0）：`wd=1e-4` 2.707、`enc_lr=3e-5` 2.712（默认 O3 fold0 2.741）；
   - Round2 组合 `enc_lr=3e-5 + wd=1e-4` **3 折 2.62 ± 0.06 / SDR@5 0.929**
     （2.654 / 2.663 / 2.557；fold1/2 已补完）；
   - lr 1e-4/4e-4、wing 1.0、aug-strong 均变差。详见 EXPERIMENT_LOG §7.6 / `logs/hp_runs.tsv`。
7. **消融计划**（EXPERIMENT_LOG §7.8，只做 3 个核心对照）：
   E3-M-SS-HP（Merlin 单分支 + HP）、E3-SS-HP（bottleneck + HP）、E3-O2a-HP（multi 融合 + bi-scan + 无 FUE + HP）。
8. ✅ **A1 消融完成（2026-12-18 01:58）**：E3-M-SS-HP（Merlin-only + SimSiam + HP）
   3 折 **2.64 ± 0.20 mm / SDR@5 0.920**（2.606 / 2.853 / 2.468）；
   相对 E3-O3-HP（2.62 ± 0.06 / 0.929）差 0.02 mm、方差更大。
   记录 `logs/a1_driver.log` / `logs/ablation_runs.tsv`。A2、A3 已完成；分割对比模型可启动。
9. ✅ **A2 重跑完成（2026-12-19 04:07）**：E3-SS-HP（Dual bottleneck + SimSiam + HP）
   3 折 **2.71 ± 0.12 mm / SDR@5 0.921**（2.816 / 2.724 / 2.575）；
   相对 E3-O3-HP（2.62 ± 0.06 / 0.929）差 0.085 mm、SDR@5 −0.008。
   记录 `logs/a2_rerun_driver.log` / `logs/ablation_runs.tsv`。
10. ✅ **A3 消融完成（2026-12-21 21:47）**：E3-O2a-HP（Dual + multi 融合 + bi-scan + 无 FUE + HP）
    3 折 **2.64 ± 0.13 mm / SDR@5 0.933**（2.670 / 2.755 / 2.496）；
    相对 E3-O3-HP（2.62 ± 0.06 / 0.929）MRE +0.02 mm、SDR@5 +0.004。
    记录 `logs/a3_driver.log` / `logs/ablation_runs.tsv`。A1–A3 核心消融全部完成。
11. ✅ **Root 分割对比模型完成（2026-12-23 14:01）**：SegResNetDS **0.9562 ± 0.0032 / IoU 0.9169**、
    SwinUNETR **0.9518 ± 0.0008 / 0.9091**、SegMamba **0.9515 ± 0.0029 / 0.9087**；
    均高于 E3-O3-HP（0.9486 / 0.9033）和归档基线 0.948。记录 `logs/seg_cmp_driver.log` / `logs/seg_cmp_runs.tsv`。

## SOTA 对比（任务：3D CTA 主动脉瓣 5 点 landmark 定位，3 折均值）

任务：3D CTA 主动脉瓣 **5 点 landmark 检测**（L / R / N / LCA / RCA，热图回归；指标 MRE / SDR@5）。

| 类别 | ID | 模型 / 预训练 | 参数量 | MRE (mm) | SDR@5 | 说明 |
|---|---|---|---|---|---|---|
| 基线 | E0 | SegResNetDS scratch | — | 3.23 ± 1.53 | 0.932 | 归档分母 |
| 基线 | E2 | Merlin release | 124.9M | 2.89 ± 0.38 | 0.924 | 单分支对照 |
| 基线 | B1 | BasicUNet3D scratch | 5.7M | 3.59 ± 1.38 | 0.913 | 小 CNN 下界 |
| 基线 | B2 | SegResNet3D scratch | 4.7M | 4.07 ± 3.00 | 0.922 | fold0 异常 |
| 基线 | B3 | UNETR3D scratch（未调参） | 10.9M | 9.03 ± 3.49 | 0.813 | 弱基线 |
| 基线 | B4 | Merlin scratch | 124.9M | 3.40 ± 0.38 | 0.894 | 架构对照 |
| 基线 | B5 | Dual scratch | 126.8M | 3.22 ± 0.62 | 0.888 | 架构对照 |
| **最终** | **E3-O3-HP** | **Dual（multi-fusion + 三向 Hilbert + FUE）+ SimSiam，`enc_lr=3e-5`、`wd=1e-4`** | **126.97M** | **2.62 ± 0.06** | **0.929** | **最终模型** |

注：MRE / SDR@5 为 3 折均值；所有模型同折、同 420 例、同评估协议。
E3-M / E3-M-SS / E3 / E3-SS / E3-H / E3-H-SS 以及 O1/O2/O3/O6/R4、单折 O4/O5/R1–R3
都是调优过程的中间工程对照，不列入最终 SOTA 表；详见 EXPERIMENT_LOG §7。

归档分割：root 整卷 Dice 0.948，calc 滑窗 Dice 0.687；E4（O3）root 0.9486 持平，calc 0.6104 未超（fold0 异常塌缩）。
后续分割只保留 **root** 任务，calc 不再跑新实验（脚本保留仅用于复现历史结果）；A1–A3 核心消融已完成，Root 分割对比（SegResNetDS 0.9562、SwinUNETR 0.9518、SegMamba 0.9515）均高于 E3-O3-HP 0.9486。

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

# 下游分割：O3 编码器（后续只跑 root；calc 不再安排新实验）
bash run_seg.sh --target root --arch dual --adabn --fusion multi --o3 \
  --merlin-ckpt logs/20261208_235341/encoder_dual.pth
```

基线/架构对照用 `ARCH=` 覆盖：`segresnet`、`basicunet`、`segresnet_plain`、
`unetr`、`merlin_scratch`、`dual_scratch`。

每次 run 的产物在 `logs/<YYYYmmdd_HHMMSS>/`（`log.csv`、`best.pth`、`last.pth`、TensorBoard），
实时 stdout 统一写仓库根目录 `out.log`；顺序/并发 driver 在每折结束时复制到对应 run 目录的 `stdout.log`。
`logs/` 不提交 git。
