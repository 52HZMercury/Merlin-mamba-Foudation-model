# Merlin × HilbertMamba 瓣膜基础模型

3D CTA 主动脉瓣下游任务（5 点 landmark、主动脉根/钙化分割）的基础模型实验。
编码器为 **Merlin I3ResNet（CNN）+ HilbertMamba（3D Hilbert 曲线 + Bi-Mamba）双分支**，
先在 2786 例无标注 CTA 上做自监督预训练，再在 420 例 huaxi GT 上做 3 折下游微调。

## 当前进度

- ✅ 基线：E0 SegResNetDS、E2 Merlin release、E3-M（旧 E3b SimMIM）、E3-M-SS（旧 E3c SimSiam）、B1–B5
- ✅ E3 SimMIM 预训练：`logs/20261208_132657/encoder_dual.pth`（3.2 h）
- ✅ E3 下游 3 折：**3.02 ± 0.17 mm / SDR@5 0.913**（低于 E2 / E3-M / E3-M-SS）
- ✅ E3-SS SimSiam 预训练：`logs/20261208_235341/encoder_dual.pth`（3.5 h）
- ✅ E3-SS 下游 3 折：**2.67 ± 0.18 mm / SDR@5 0.914**（与 E3-M-SS 持平）
- ✅ E3-H SimMIM 预训练：`logs/20261210_004053/encoder_hilbert.pth`（0.8 h）
- ✅ E3-H 下游 3 折：**4.83 ± 0.19 mm / SDR@5 0.642**（Hilbert-only 明显弱）
- ✅ E3-H-SS SimSiam 预训练：`logs/20261210_175500/encoder_hilbert.pth`（0.9 h）
- ✅ E3-H-SS 下游 3 折：**4.94 ± 0.11 mm / SDR@5 0.647**（与 E3-H 持平）
- ✅ O1 预训练完成：`logs/20261210_210608/encoder_dual.pth`（5.0 h，loss −0.9784）
- ✅ O1 下游 3 折：**3.03 ± 0.21 mm / SDR@5 0.904**（低于 E3-SS 2.67；参数恢复无增益，下一步 O2）
- ✅ O2a 下游 3 折：**2.78 ± 0.06 mm / SDR@5 0.918**（multi 融合 + E3-SS 编码器，11.1 h）
- ✅ O2b 下游 3 折：**2.82 ± 0.11 mm / SDR@5 0.914**（multi 融合 + O1 编码器，10.9 h）
- ✅ O3 下游 3 折：**2.64 ± 0.12 mm / SDR@5 0.924**（O2a + 三向 Hilbert + FUE，6.9 h；比 O2a 三折全改善）
- ✅ O4a fold 0：**3.765 mm / SDR@5 0.898**（O3 + 16³ attention，比 O3 差 1.02 → 负结果，停止补折）
- ✅ O4b fold 0：**2.837 mm / SDR@5 0.905**（O3 + Mamba-2，比 O3 fold0 差 0.096 → 停止补折）
- 🛑 O4 路线停止：attention 3.765 / Mamba-2 2.837，均不如 O3 fold0 2.741
- ✅ O5 fold 0：**2.846 mm / SDR@5 0.908**（六向 Hilbert + 可学习权重，比 O3 fold0 差 0.105 → 负结果，停止补折）
- ✅ O6 下游 3 折：**2.74 ± 0.30 mm / SDR@5 0.917**（O3 + SimSiam 继续预训练；未超过 O3，基座仍 O3）
- ✅ E3-O3-R1 fold 0：**4.340 mm / SDR@5 0.810**（coord L1 + EMD，当前权重下明显变差 → 停止）；
  降权 25 ep 诊断 ep24 3.425（O3 同 epoch 3.346），不再崩但无增益，待定是否跑完整 300 ep
- ✅ E3-O3-R2 fold 0：**3.895 mm / SDR@5 0.822**（64³ ROI heatmap refiner；仅 LCA 略好 → 负，停止）
- ✅ E3-O3-R3 fold 0：**2.788 mm / SDR@5 0.930**（5 点几何 MLP refiner；比 O3 2.744 略差 → 负，停止）
- ✅ E3-O3-R4 fold 0：**2.720 mm / SDR@5 0.902**（120mm ROI 裁剪后再走 Hilbert；MRE 略好 0.021、SDR@5 略差）
- ▶ E3-O3-R4 fold 1/2 运行中（`logs/20261214_232539`，预计 ~3–4 h）
- 📚 E3-O3-R1–R5 后续路线（文献调研）见 EXPERIMENT_LOG §7；基座已定为 O3
- ⏳ E4 分割、E5–E7；优化方案与文献见 EXPERIMENT_LOG §7

完整实验矩阵、配方和记录见 **[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)**；
旧 v0.22 日志归档在 [docs/EXPERIMENT_LOG_v0.22_archive.md](docs/EXPERIMENT_LOG_v0.22_archive.md)。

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
| **O3** | **O2a + 三向 Hilbert 扫描 + FUE** | **2.64 ± 0.12** | **0.924** |
| O6 | O3 + SimSiam 继续预训练 | 2.74 ± 0.30 | 0.917 |
| B1 | BasicUNet3D scratch | 3.59 ± 1.38 | 0.913 |
| B2 | SegResNet3D scratch | 4.07 ± 3.00 | 0.922 |
| B3 | UNETR3D scratch（未调参） | 9.03 ± 3.49 | 0.813 |
| B4 | Merlin scratch | 3.40 ± 0.38 | 0.894 |
| B5 | Dual scratch | 3.22 ± 0.62 | 0.888 |

归档分割：root 整卷 Dice 0.948，calc 滑窗 Dice 0.687。
当前 E3 / E3-SS / E3-H / E3-H-SS / O1 / O2a / O2b / O3 / O6 均已出结果。
O3（三向 Hilbert + FUE）3 折 **2.64 ± 0.12 / SDR@5 0.924**，为当前均值最低；
但仅比单分支 E3-M-SS / E3-SS 的 2.67 好 0.03，fold 2 略差，优势在噪声内。
O4a（O3 + 16³ attention）3.765、O4b（O3 + Mamba-2）2.837、O5（六向 Hilbert）2.846、
O6（O3 + SimSiam 继续预训练）2.74、R1（coord L1 + EMD）4.340、R2（ROI refiner）3.895、
R3（5 点几何 refiner）2.788，均不如 O3；O4/O5/O6/R1/R2/R3 路线停止。
当前最优仍是 **O3 2.64 ± 0.12 / SDR@5 0.924**。
R4（120mm ROI 裁剪后再走 Hilbert）fold0 2.720 / 0.902：MRE 略好、SDR@5 略差；fold1/2 运行中。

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
├── merlin_net.py           Merlin I3ResNet + 解码器；dual / scratch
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
# E3 双分支 SimMIM（默认 100 ep × 100 iter，mask 0.75）
bash run_ssl.sh
# E3-SS 双分支 SimSiam
bash run_ssl.sh --objective simsiam
# O6：O3 架构 + SimSiam 继续预训练
bash run_ssl.sh --objective simsiam --o3 \
  --merlin-ckpt logs/20261208_235341/encoder_dual.pth
# E3-H / E3-H-SS（Hilbert-only）
ARCH=hilbert bash run_ssl.sh
ARCH=hilbert bash run_ssl.sh --objective simsiam

# 下游 landmark（用预训练编码器初始化）
bash run_train.sh --grid merlin --fold 0 --arch dual --adabn \
  --merlin-ckpt logs/<TS>/encoder_dual.pth
# O3：三向 Hilbert 扫描 + FUE（基于 O2a）
bash run_train.sh --grid merlin --fold 0 --arch dual --adabn --fusion multi --o3 \
  --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth
# E3-O3-R1：O3 + soft-argmax 坐标 L1 + EMD
bash run_train.sh --grid merlin --fold 0 --arch dual --adabn --fusion multi --o3 \
  --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth \
  --w-coord 0.01 --w-emd 0.2
# E3-O3-R4：O3 + 120mm 瓣膜 ROI 裁剪后再走 Hilbert
bash run_train.sh --grid merlin --fold 0 --arch dual --adabn --fusion multi --r4 \
  --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth
# O4a：O3 + 16³ 轻量 attention
bash run_train.sh --grid merlin --fold 0 --arch dual --adabn --fusion multi --o4 \
  --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth
# O5：六向 Hilbert 扫描 + 可学习扫描权重
bash run_train.sh --grid merlin --fold 0 --arch dual --adabn --fusion multi --o5 \
  --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth
# 下游分割
bash run_seg.sh --target root --arch dual --adabn \
  --merlin-ckpt logs/<TS>/encoder_dual.pth
bash run_seg.sh --target calc --arch dual --adabn \
  --merlin-ckpt logs/<TS>/encoder_dual.pth \
  --patch 64,64,32 --w-bce 0.1 --sw --val-interval 20
```

基线/架构对照用 `ARCH=` 覆盖：`segresnet`、`basicunet`、`segresnet_plain`、
`unetr`、`merlin_scratch`、`dual_scratch`。

每次 run 的产物在 `logs/<YYYYmmdd_HHMMSS>/`（`log.csv`、`best.pth`、`last.pth`、TensorBoard），
实时 stdout 统一写仓库根目录 `out.log`；顺序/并发 driver 在每折结束时复制到对应 run 目录的 `stdout.log`。
`logs/` 不提交 git。
