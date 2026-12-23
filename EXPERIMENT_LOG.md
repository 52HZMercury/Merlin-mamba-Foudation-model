# Merlin × HilbertMamba 实验日志（v2.0）

> **v2.0（2026-12-13）重构**：合并重复的“优化方案 / 实验记录 / 风险”章节，统一为
> “结果 → 优化历史 → 文献 → 后续路线”一条线。数据、折划分、评估协议和所有结果数字不变。
> v1.0（2026-12-04 重置）与 v0.22 旧日志见 git 历史；v0.22 另归档在
> `docs/EXPERIMENT_LOG_v0.22_archive.md`。
>
> 当前主线：**Merlin I3ResNet + HilbertMamba 双分支**，先在 2786 例无标注 CTA 上做 SSL，
> 再在 420 例 huaxi GT 上做 5 点 landmark 与 E4 分割（仅 root；对比模型进行中）。

---

## 0. 当前状态

### 0.1 一句话

**最终模型：E3-O3-HP（O3 + `enc_lr=3e-5` + `wd=1e-4`），3 折 2.62 ± 0.06 mm / SDR@5 0.929。**
比最强对比基线 E2（2.89 / 0.924）好 0.27 mm；相对调优过程中间工程 E3-M-SS / E3-SS（2.67）
好 0.05 mm（后者不列入 SOTA 表）。默认 O3 为 2.64 ± 0.12 / 0.924。
O4（attention / Mamba-2）、O5（六向 Hilbert）、O6（O3 + SimSiam 继续预训练）、
R1（coord/EMD）、R2（ROI refiner）、R3（5 点几何 refiner）、R4（120 mm ROI 裁剪）都是负结果；
**架构基座锁定 O3，最终配方为 E3-O3-HP。**

### 0.2 3 折排行榜（landmark）

| 臂 | 模型 / 初始化 | MRE (mm) | SDR@5 | 备注 |
|---|---|---|---|---|
| **E3-O3-HP** | **O3 + `enc_lr=3e-5` + `wd=1e-4`** | **2.62 ± 0.06** | **0.929** | **当前最佳；方差最小** |
| O3 | O2a + 三向 Hilbert + FUE（默认配方） | 2.64 ± 0.12 | 0.924 | 默认 O3 |
| A1 E3-M-SS-HP | Merlin-only + SimSiam + HP | 2.64 ± 0.20 | 0.920 | 消融：双分支/Hilbert 贡献 |
| A2 E3-SS-HP | Dual + bottleneck + SimSiam + HP | 2.71 ± 0.12 | 0.921 | 消融：multi 融合贡献（重跑） |
| A3 E3-O2a-HP | Dual + multi 融合 + bi-scan + 无 FUE + HP | 2.64 ± 0.13 | 0.933 | 消融：三向 Hilbert + FUE 贡献 |
| E3-M-SS | Merlin 单分支 + SimSiam（归档 E3c） | 2.67 ± 0.21 | 0.926 | SDR@5 最高 |
| E3-SS | Dual + SimSiam | 2.67 ± 0.18 | 0.914 | 与单分支持平 |
| R4 | O3 + 120mm ROI 裁剪后再走 Hilbert | 2.73 ± 0.13 | 0.907 | 未超过 O3；fold2 2.871 |
| O6 | O3 + SimSiam 继续预训练 | 2.74 ± 0.30 | 0.917 | 未超过 O3；fold1 明显变差 |
| E3-M | Merlin 单分支 + SimMIM（归档 E3b） | 2.78 ± 0.32 | 0.923 | |
| O2a | E3-SS 编码器 + multi 融合 | 2.78 ± 0.06 | 0.918 | 方差最小 |
| O2b | O1 编码器 + multi 融合 | 2.82 ± 0.11 | 0.914 | 比 O1 好 0.21 |
| E2 | Merlin release | 2.89 ± 0.38 | 0.924 | |
| E3 | Dual + SimMIM | 3.02 ± 0.17 | 0.913 | |
| O1 | Dual + Hilbert 48/96/192/384 + SimSiam | 3.03 ± 0.21 | 0.904 | 参数恢复无增益 |
| B5 | Dual scratch | 3.22 ± 0.62 | 0.888 | |
| E0 | SegResNetDS scratch | 3.23 ± 1.53 | 0.932 | |
| B4 | Merlin scratch | 3.40 ± 0.38 | 0.894 | |
| B1 | BasicUNet3D scratch | 3.59 ± 1.38 | 0.913 | |
| B2 | SegResNet3D scratch | 4.07 ± 3.00 | 0.922 | fold 0 异常 |
| E3-H | Hilbert-only + SimMIM | 4.83 ± 0.19 | 0.642 | 分支下界 |
| E3-H-SS | Hilbert-only + SimSiam | 4.94 ± 0.11 | 0.647 | 与 E3-H 持平 |
| B3 | UNETR3D scratch（未调参） | 9.03 ± 3.49 | 0.813 | 仅作下界 |

### 0.3 单折筛选（未补折）

| 臂 | 改动 | fold 0 MRE | SDR@5 | 判定 |
|---|---|---|---|---|
| O4a | O3 + 16³ self-attention | 3.765 | 0.898 | 负；RCA 3.41 → 8.49，停止 |
| O4b | O3 + Mamba-2（无 attention） | 2.837 | 0.905 | 负；比 O3 fold0 差 0.096，停止 |
| O5 | O3 + 六向 Hilbert + 可学习权重 | 2.846 | 0.908 | 负；scan 权重全均匀，停止 |
| E3-O3-R1 | O3 + soft-argmax 坐标 L1 + EMD | 4.340 | 0.810 | 负；比 O3 fold0 差 1.60，停止 |
| E3-O3-R2 | O3 粗点 + 64³ ROI heatmap refiner | 3.895 | 0.822 | 负；比 O3 2.744 差 1.15，停止 |
| E3-O3-R3 | O3 5 点 + 距离/角度/置信度 → MLP refiner | 2.788 | 0.930 | 负；比 O3 2.744 差 0.04，停止 |

> O3 超参数 Round1（fold0，详见 §7.6）：`wd=1e-4` 2.707、`enc_lr=3e-5` 2.712；
> Round2 组合 `enc_lr=3e-5 + wd=1e-4` 3 折 **2.62 ± 0.06 / SDR@5 0.929**（E3-O3-HP，当前最佳）。

### 0.4 当前判断

1. **容量不是瓶颈**：O1 把 Hilbert 从 1.85M 加到 15.67M，反而 3.03。
2. **多尺度融合方向对但不够**：O2b 比 O1 好 0.21，O2a 仍不如 E3-SS。
3. **三向 Hilbert + FUE 是唯一正结果**：O3 比 O2a 三折全改善（−0.14），但只比 E3-SS 好 0.03。
4. **继续换扫描朝向 / 换 Mamba 块没有信号**：O4a/O4b/O5 均负。
5. **局部细节/训练目标路线也未成功**：R1 loss、R2 ROI refiner、R3 几何 refiner、
   R4 ROI 裁剪全部为负；RCA 仍是最大误差（O3 2.81），但当前数据规模下后处理与 ROI 方案没有带来增益。
6. **最终基座锁定 O3**：O6 2.74、R4 2.73 均不如 O3 2.64；后续以 O3 为唯一基座。
7. **代码已回退到 O3 状态（2026-12-15，git `11a83f6`）**：O4/O5/O6/R1–R4 的代码、
   `--o4`/`--o4-mamba2`/`--o5`/`--r4`/`--w-coord`/`--w-emd` 参数及 `refine.py` /
   `graph_refine.py` 已移除；当前代码只保留到 O3（`--o3 --fusion multi`）。
8. **O3 超参 Round1/Round2**：Round1 `wd=1e-4` 2.707、`enc_lr=3e-5` 2.712（fold0）；
   Round2 组合 `enc_lr=3e-5 + wd=1e-4` 3 折 **2.62 ± 0.06 / SDR@5 0.929**（E3-O3-HP，当前最佳）；
   lr 1e-4/4e-4、wing 1.0、aug-strong 均变差。
9. **E4 分割完成（2026-12-17）**：O3 编码器 root 3 折 **0.9486 ± 0.004**（基线 0.948，持平）；
   calc 3 折 **0.6104 ± 0.140**（fold0 0.4151 异常塌缩，fold1 0.7341，fold2 0.6820；
   基线 0.687，未超）。**后续分割只做 root，calc 不再跑；E5–E7 已取消（2026-12-21）。**
10. **A1 消融完成（2026-12-18 01:58）**：E3-M-SS-HP（Merlin-only + SimSiam + HP）
    3 折 **2.64 ± 0.20 mm / SDR@5 0.920**（2.606 / 2.853 / 2.468），
    相对最终模型 E3-O3-HP（2.62 ± 0.06 / 0.929）略差 0.02 mm、方差更大；
    双分支/多尺度融合/三向 Hilbert+FUE 组合增益较小（见 §7.8）。A2、A3 已完成；
    分割对比模型等后续可启动。
11. **A2 重跑完成（2026-12-19 04:07）**：E3-SS-HP（Dual bottleneck + SimSiam + HP）
    3 折 **2.705 ± 0.122 mm / SDR@5 0.921**（2.816 / 2.724 / 2.575；
    SDR@2 0.469 / SDR@10 0.978）；比 E3-O3-HP（2.62 ± 0.06 / 0.929）差 +0.085 mm / −0.008；
    详见 §7.8。A2 已作废的初跑 2.594 ± 0.141 / 0.927 不采用。
12. **A3 消融完成（2026-12-21 21:47）**：E3-O2a-HP（Dual + multi 融合 + bi-scan + 无 FUE + HP）
    3 折 **2.640 ± 0.132 mm / SDR@5 0.933**（2.670 / 2.755 / 2.496；
    SDR@2 0.484 / SDR@10 0.980）；相对 E3-O3-HP（2.62 ± 0.06 / 0.929）MRE +0.02 mm、
    SDR@5 +0.004：三向 Hilbert + FUE 的增益在均值上不明确/在折间噪声内；
    相对 A2（2.705 / 0.921）均值 −0.065 mm、SDR@5 +0.012，multi 融合有利。详见 §7.8。
13. **Root 分割对比模型完成（2026-12-23 14:01）**：SegResNetDS **0.9562**、SwinUNETR **0.9518**、
    SegMamba **0.9515**（3 折 Val Dice）；三者均高于 E3-O3-HP（0.9486）和归档基线 0.948。
    SegResNetDS 最高（0.9562 ± 0.0032 / IoU 0.9169）；SwinUNETR 0.9518 ± 0.0008 / 0.9091；
    SegMamba 0.9515 ± 0.0029 / 0.9087。drive/记录见 §7.9。

---

## 1. 目标、数据与评估协议

### 1.1 目标

- 预训练：2786 例无标注 CTA，零标签；比较 SimMIM / SimSiam、单分支 / 双分支。
- 下游：420 例 huaxi GT，5 点 landmark（L / R / N / LCA / RCA），3 折。
- 后续：E4 主动脉根分割（仅 root）；E5–E7 已取消（2026-12-21）。

### 1.2 数据与折

| 项 | 设定 |
|---|---|
| 下游 | 420 例 huaxi GT；3 折 123/67、127/63、130/60 |
| 外部 | carry 230 例，单独报，不参与早停 |
| 预训练 | 2786 例可用裁剪图；与下游 420 例患者 ID 零重叠 |
| 标注缺失 | 每任务都带 existence mask；损失和指标都按 mask 屏蔽 |
| 方向 | LPS |

标注覆盖（`gt/` 实际文件数，huaxi/190）：

| 文件 | 数量 |
|---|---|
| L | 188 |
| R | 174 |
| N | 166 |
| LCA | 190 |
| RCA | 188 |
| annulus | 188 |
| root | 177 |
| calcification | 177 |

### 1.3 栅格与预处理

| 参数 | 值 |
|---|---|
| 目标 spacing | 1.5 × 1.5 × 3.0 mm |
| 输出尺寸 | 224 × 224 × 160 |
| 裁剪中心 | TotalSegmentator whole-heart 质心 + 群体偏移（+16 mm 右，+16 mm 上） |
| 插值 | 图像 linear；mask nearest；常数填充 −1000 HU |
| 归一化 | 固定 [−1000, 1000] → [0, 1] |

### 1.4 评估

- 3 折 mean ± std；carry 外部集单独报。
- Landmark：MRE、SDR@2/5/10 mm；按点、按 existence mask 统计。
- 主指标 **SDR@5 mm**：3 mm 层厚下 SDR@2 偏低是栅格限制，不是模型差异。
- 分割：Dice / IoU / HD95 / 连通域检出率；root 整卷、calc 滑窗。
- 严格比较用**逐例配对 Wilcoxon**，p<0.05 才算改进；n=3 的均值差不等于显著。

---

## 2. 模型

### 2.1 总览

```
CT (B,1,224,224,160)
├─ Merlin：I3ResNet-152（release 权重，BN 冻结）→ skips + 2048@7×7×10
├─ HilbertMamba：trilinear 128³ → 64³/32³/16³/8³
│   每级 GSC + 2×MambaLayer（Hilbert 展平 → Bi-Mamba v3 → 逆展平）
└─ 融合 → 5 级 deconv 解码器 → 5ch landmark / 1ch root / 1ch calc
```

### 2.2 Merlin 分支

- `I3ResNet(ResNet-152 inflated)`，加载 release checkpoint 的 `encode_image.i3_resnet.*`，strict。
- BN affine 冻结；默认 eval + release running stats；下游可用 `--adabn` 在 CTA 上重估。
- 输入 LPS → 内部翻 X/Y 成 RAS；约 121.7M。

### 2.3 HilbertMamba 分支

- 输入整卷 224×224×160 → trilinear 到 128³（立方体、边长 2 的幂）。
- `Hilbert3DMapper` 预计算 side 64/32/16/8 的 Hilbert 序；每个 `MambaLayer` 缓存 `P/P_inv`。
- `dims=(16,32,64,128)`、`depths=(2,2,2,2)`；每级 GSC + 2 MambaLayer + InstanceNorm + MlpChannel。
- Bi-Mamba v3（`bimamba_type="v3"`、`nslices=[64,32,16,8]`）来自 SegMamba 定制 `mamba_ssm`。
- 输出 stage3 = 8³ × 128；`MlpChannel` 输出仍是 `dims[-1]`（不是 2×）。
- 参数量：当前 dims **1.85M**；O1 dims 48/96/192/384 **15.67M**。

### 2.4 融合

- **bottleneck**（旧默认）：`h = Conv3d(128→256, 1)(hilbert_stage3)`，零初始化，加到 Merlin layer4。
- **multi**（O2a）：Hilbert 64³/32³/16³/8³ 四级特征经 `GatedFusion` 注入解码器
  56×56×80 / 28×28×40 / 14×14×20 / 7×7×10；`proj_h` 与 gate 零初始化，起点等价 Merlin-only。
- **O3**：三向 Hilbert + FUE，仍用 multi 融合；不改 Merlin 编码器/解码器。

### 2.5 任务头

- Landmark：5 通道热图，权重零初始化 + bias −4（稀疏热图起点）。
- 分割：1 通道，root / calc 分开训练。

### 2.6 参数量对照

| 配置 | Hilbert 编码器 | dual 总参数 |
|---|---|---|
| O2a / O3 / O5（16/32/64/128） | 1.85M | 126.97M |
| O1 / O2b（48/96/192/384） | 15.67M | 140.71–140.97M |
| O4a（+16³ attention） | 1.85M + 0.30M | 127.27M |
| O4b（Mamba-2） | ~1.7M | 126.86M |

---

## 3. 预训练

### 3.1 配方

**SimMIM（主线）**

```yaml
data: 2786 例预训练裁剪图
input: 224×224×160；[−1000,1000] → [0,1]
mask: 16×16×16 block，ratio 0.75
objective: 3D 掩码重建，只在被遮体素上算 L1
batch: 4；bf16；grad clip 12
optimizer: AdamW
  Merlin encoder      lr 1e-5
  Hilbert + fusion    lr 2e-4
  decoder / head      lr 2e-4
  weight_decay 1e-5
schedule: warmup 100 iter + cosine
budget: 100 iter/epoch × 100 epoch
output: logs/<TS>/encoder_dual.pth（merlin.* / hilbert.* / fuse.*）
```

**SimSiam（对照）**

- 100 ep × 100 iter；双视图 rotate ±0.15 / translate ±5 vox / scale ±10%，禁翻转。
- 双分支特征 `2048 + dims[-1]`；proj 2176→512→512→512，pred 512→128→512；stop-grad + 对称负余弦。
- 不经过 fusion，保证两条分支都拿到梯度。

### 3.2 2×3 矩阵

| 分支 \ 目标 | SimMIM | SimSiam |
|---|---|---|
| Merlin | E3-M（归档 E3b） | E3-M-SS（归档 E3c） |
| HilbertMamba | E3-H | E3-H-SS |
| 双分支 | E3 | E3-SS |

### 3.3 下游基线（scratch，不预训练）

| ID | 模型 | 参数量 | 结果 |
|---|---|---|---|
| B1 | BasicUNet3D | 5.7M | 3.59 ± 1.38 / 0.913 |
| B2 | SegResNet3D | 4.7M | 4.07 ± 3.00 / 0.922 |
| B3 | UNETR3D（未调参） | 10.9M | 9.03 ± 3.49 / 0.813 |
| B4 | Merlin scratch | 124.9M | 3.40 ± 0.38 / 0.894 |
| B5 | Dual scratch | 126.8M | 3.22 ± 0.62 / 0.888 |

---

## 4. 下游任务与训练配方

### 4.1 5 点 landmark

- 420 例 huaxi GT，3 折；每折 val 只含人工标注。
- 目标：L / R / N / LCA / RCA 五点热图。
- 损失：逐点 MSE + SoftDice（并集前景掩蔽）+ AdaptiveWing，乘 existence mask。

### 4.2 分割

- root：整卷训练/推理，BCE(pos_weight=5) + Dice。
- calc：前景中心 patch 64×64×32（`--fg-prob 0.8`），BCE(pos_weight=50, `--w-bce 0.1`) + Dice；
  滑窗推理（`--sw`，stride=patch/2）。

### 4.3 E5–E7（已取消，2026-12-21）

原计划内容（不再执行）：

| ID | 内容 | 目标 |
|---|---|---|
| E5 | 瓣环平面自动定位 | 平面夹角 4°，中心距离 ~2 mm |
| E6 | 窦最低点 / 左冠开口 | 平均距离 +1 mm 左右 |
| E7 | 钙化三维坐标 + LBBB | 最好 F1 = 0.85 |

### 4.4 训练配方

```yaml
optimizer: AdamW
lr: decoder/head 2e-4 | Merlin encoder 1e-5 | Hilbert+fusion 2e-4
scheduler: cosine, warmup 10 epoch
weight_decay: 1e-5
amp: bf16
batch: 4（224×224×160）
epochs: 300，early stop patience 50
loss: MSE + Dice + Wing，逐点乘 existence mask
aug: rotate ±0.15 rad, translate ±5 voxel, scale ±10%, gauss σ=0.05, p=0.3；禁止 flip
bn: Merlin 编码器全程 eval()（--adabn 除外）
norm: [−1000,1000] → [0,1]
```

### 4.5 参数分组

- Merlin：lr 1e-5，BN affine 冻结。
- Hilbert + fusion：lr 2e-4，从头训练。
- 解码器 / 任务头：lr 2e-4。
- 预训练和下游都按这三组分别设 lr。

---

## 5. 实验矩阵（设计）

| ID | 编码器 / 初始化 | 预训练 | 下游 | 折 | 状态 |
|---|---|---|---|---|---|
| E0 | SegResNetDS scratch | — | landmark | 3 | 归档，作分母 |
| E2 | Merlin release | — | landmark | 3 | 归档，作单分支对照 |
| B1–B5 | 小 CNN / Transformer / scratch 对照 | — | landmark | 3 | ✅ 完成 |
| E3-M | Merlin + SimMIM | 2786 | landmark | 3 | 归档（旧 E3b） |
| E3-M-SS | Merlin + SimSiam | 2786 | landmark | 3 | 归档（旧 E3c） |
| E3-H | HilbertMamba + SimMIM | 2786 | landmark | 3 | ✅ 完成 |
| E3-H-SS | HilbertMamba + SimSiam | 2786 | landmark | 3 | ✅ 完成 |
| E3 | Dual + SimMIM | 2786 | landmark | 3 | ✅ 完成 |
| E3-SS | Dual + SimSiam | 2786 | landmark | 3 | ✅ 完成 |
| O1 | Dual + Hilbert 48/96/192/384 + SimSiam | 2786 | landmark | 3 | ✅ 完成 |
| O2a | E3-SS 编码器 + multi 融合 | 复用 | landmark | 3 | ✅ 完成 |
| O2b | O1 编码器 + multi 融合 | 复用 | landmark | 3 | ✅ 完成 |
| O3 | O2a + 三向 Hilbert + FUE | 复用 | landmark | 3 | ✅ 完成 |
| O4a | O3 + 16³ self-attention | 复用 | landmark | 1 | ✅ 负，停止 |
| O4b | O3 + Mamba-2 | 复用 | landmark | 1 | ✅ 负，停止 |
| O5 | O3 + 六向 Hilbert + 可学习权重 | 复用 | landmark | 1 | ✅ 负，停止 |
| O6 | O3 + SimSiam 继续预训练 | 2786 | landmark | 3 | ✅ 完成：2.74 ± 0.30 / 0.917；不如 O3，基座仍 O3 |
| E3-O3-R1 | O3 + soft-argmax 坐标 L1 + EMD | — | landmark | 1 | ✅ fold0 4.340；负，停止 |
| E3-O3-R2 | O3 + 64³ ROI heatmap refiner | — | landmark | 1 | ✅ fold0 3.895；负，停止 |
| E3-O3-R3 | O3 + 5 点几何/MLP refiner | — | landmark | 1 | ✅ fold0 2.788；负，停止 |
| E3-O3-R4 | O3 + 120mm ROI 裁剪后再走 Hilbert | — | landmark | 3 | ✅ 完成：**2.73 ± 0.13 / 0.907**；未超 O3 |
| E4 | O3 encoder | — | root / calc 分割 | 3×2 | ✅ 完成：root **0.9486**（持平基线 0.948）；calc **0.6104**（fold0 异常 0.4151，未超基线 0.687） |
| E5–E7 | — | — | plane / points / LBBB | — | ❌ 取消（2026-12-21） |

> 基座约定：O6 3 折 2.74 > O3 2.64，**基座确定为 O3**；后续 R1–R5 全部基于 O3。

---

## 6. 实验结果

### 6.1 逐折 MRE（mm）

| 臂 | fold 0 | fold 1 | fold 2 | 均值 ± std | SDR@5 |
|---|---|---|---|---|---|
| E0 | 4.991 | 2.406 | 2.289 | 3.23 ± 1.53 | 0.932 |
| E2 | 2.862 | 3.274 | 2.521 | 2.89 ± 0.38 | 0.924 |
| E3-M | 3.026 | 2.897 | 2.421 | 2.78 ± 0.32 | 0.923 |
| E3-M-SS | 2.665 | 2.886 | 2.462 | 2.67 ± 0.21 | 0.926 |
| B1 | 5.169 | 2.608 | 2.983 | 3.59 ± 1.38 | 0.913 |
| B2 | 7.525 | 2.373 | 2.303 | 4.07 ± 3.00 | 0.922 |
| B3 | 7.564 | 13.014 | 6.518 | 9.03 ± 3.49 | 0.813 |
| B4 | 3.616 | 2.965 | 3.625 | 3.40 ± 0.38 | 0.894 |
| B5 | 2.718 | 3.039 | 3.909 | 3.22 ± 0.62 | 0.888 |
| E3 | 2.822 | 3.110 | 3.114 | 3.02 ± 0.17 | 0.913 |
| E3-SS | 2.807 | 2.746 | 2.464 | 2.67 ± 0.18 | 0.914 |
| E3-H | 4.773 | 5.044 | 4.672 | 4.83 ± 0.19 | 0.642 |
| E3-H-SS | 4.853 | 4.897 | 5.054 | 4.94 ± 0.11 | 0.647 |
| O1 | 3.130 | 3.159 | 2.789 | 3.03 ± 0.21 | 0.904 |
| O2a | 2.819 | 2.805 | 2.707 | 2.78 ± 0.06 | 0.918 |
| O2b | 2.831 | 2.920 | 2.700 | 2.82 ± 0.11 | 0.914 |
| **O3** | **2.741** | **2.673** | **2.508** | **2.64 ± 0.12** | **0.924** |
| **E3-O3-HP** | **2.654** | **2.663** | **2.557** | **2.62 ± 0.06** | **0.929** |
| A1 E3-M-SS-HP | 2.606 | 2.853 | 2.468 | 2.642 ± 0.195 | 0.920 |
| A2 E3-SS-HP | 2.816 | 2.724 | 2.575 | 2.705 ± 0.122 | 0.921 |
| A3 E3-O2a-HP | 2.670 | 2.755 | 2.496 | 2.640 ± 0.132 | 0.933 |
| O6 | 2.613 | 3.085 | 2.533 | 2.74 ± 0.30 | 0.917 |
| R4 | 2.720 | 2.611 | 2.871 | 2.73 ± 0.13 | 0.907 |

> 每折的 SDR@2 / SDR@10、早停 epoch、逐 epoch loss 在各 run 的 `log.csv`；
> 本表只保留主指标，避免日志重复。

### 6.2 run 目录索引

| 臂 | fold 0 / 1 / 2 |
|---|---|
| E0 | `20261123_151329` / `20261123_175705` / `20261123_224747` |
| E2 | `20261120_235633` / `20261121_021601` / `20261121_031215` |
| E3-M | SSL `20261125_120053`；fold `20261125_143415` / `20261125_154918` / `20261125_170423` |
| E3-M-SS | SSL `20261125_184020`；fold `20261125_212250` / `20261125_224049` / `20261126_000251` |
| B1 | `20261204_175409` / `20261204_210302` / `20261205_002449` |
| B2 | `20261206_144805` / `20261206_180436` / `20261207_002341` |
| B3 | `20261206_163113` / `20261206_224937` / `20261207_012006` |
| B4 | `20261207_114000` / `20261207_124306` / `20261207_154819` |
| B5 | `20261207_205625` / `20261207_231224` / `20261208_011845` |
| E3 | SSL `20261208_132657`；fold `20261208_174703` / `20261208_193313` / `20261208_203302` |
| E3-SS | SSL `20261208_235341`；fold `20261209_134615` / `20261209_161059` / `20261209_192047` |
| E3-H | SSL `20261210_004053`；fold `20261210_144916` / `20261210_153854` / `20261210_155638` |
| E3-H-SS | SSL `20261210_175500`；fold `20261210_185655` / `20261210_192614` / `20261210_200135` |
| O1 | SSL `20261210_210608`；fold `20261211_105754` / `20261211_133823` / `20261211_155223` |
| O2a | `20261211_201036` / `20261211_235114` / `20261212_044849` |
| O2b | `20261211_201337` / `20261212_005756` / `20261212_043056` |
| O3 | `20261212_093244` / `20261212_135923` / `20261212_160825` |
| E3-O3-HP | `20261216_135054` / `20261216_172328` / `20261216_190223` |
| O4a | `20261212_222300`（fold0，停止） |
| O4b | `20261213_090828`（fold0，停止） |
| O5 | `20261213_165419`（fold0，停止） |
| O6 | SSL `20261213_213847`；fold `20261214_023454` / `20261214_045946` / `20261214_061218` |
| E3-O3-R1 | `20261214_121622`（fold0，停止） |
| E3-O3-R2 | refiner `20261214_194409`；eval `logs/r2_eval.json`（fold0，停止） |
| E3-O3-R3 | `20261214_203436`（extract + train/eval，fold0，停止） |
| E3-O3-R4 | `20261214_204117` / `20261214_232539` / `20261215_030303`（3 折） |

> `/logs/` 不提交 git；run 目录里的 `log.csv` / `best.pth` / `last.pth` 保留完整指标和权重。

### 6.3 关键臂逐点 MRE（mm）

| 臂 | L | R | N | LCA | RCA |
|---|---|---|---|---|---|
| E3 | 2.61 | 2.84 | 2.36 | 2.80 | 4.39 |
| E3-SS | 2.53 | 2.81 | 2.37 | 2.55 | 3.09 |
| O1 | 2.44 | 3.22 | 2.47 | 2.80 | 4.16 |
| O2a | 2.50 | 2.90 | 2.48 | 2.61 | 3.37 |
| O2b | 2.55 | 2.65 | 2.48 | 2.73 | 3.63 |
| **O3** | **2.46** | **2.84** | **2.48** | **2.61** | **2.81** |
| **E3-O3-HP** | **2.39** | **2.71** | **2.40** | **2.69** | **2.91** |
| A1 E3-M-SS-HP | 2.43 | 2.43 | 2.36 | 2.71 | 3.23 |
| A2 E3-SS-HP | 2.41 | 2.82 | 2.41 | 2.67 | 3.19 |
| A3 E3-O2a-HP | 2.42 | 2.88 | 2.36 | 2.54 | 2.98 |
| O4b（fold0） | 2.27 | 2.62 | 2.49 | 2.67 | 4.09 |
| O5（fold0） | 2.13 | 3.11 | 2.48 | 2.48 | 4.02 |
| O6 | 2.50 | 2.86 | 2.39 | 2.66 | 3.28 |
| E3-O3-R1（fold0） | 3.09 | 4.89 | 3.33 | 3.81 | 6.52 |
| E3-O3-R2（fold0） | 4.06 | 4.47 | 4.16 | 2.45 | 4.46 |
| E3-O3-R3（fold0） | 2.26 | 3.08 | 2.50 | 2.64 | 3.47 |
| E3-O3-R4（3 折） | 2.54 | 2.90 | 2.51 | 2.74 | 2.97 |
| E3-H | 3.83 | 4.90 | 3.91 | 5.16 | 6.25 |
| E3-H-SS | 3.90 | 4.65 | 4.04 | 5.08 | 6.87 |

- **RCA 始终是最大误差**；O3 已把 RCA 从 E3 的 4.39 / E3-SS 的 3.09 降到 2.81。
- O4a 的 RCA 是 8.49，16³ self-attention 明显把 RCA 带崩。
- O4b/O5 的 RCA 仍 ~4.0，说明换块/加扫描没有解决冠脉开口的局部问题。

### 6.4 单折筛选（O4/O5 与 R1–R3）

| 臂 | 最佳 epoch / 早停 | MRE | SDR@2 | SDR@5 | SDR@10 | 用时 | 结论 |
|---|---|---|---|---|---|---|---|
| O4a | 44 / 94 | 3.765 | 0.473 | 0.898 | 0.965 | 1.3 h | 负；停止 |
| O4b | 69 / 119 | 2.837 | 0.429 | 0.905 | 0.971 | 1.7 h | 负；停止 |
| O5 | 69 / 119 | 2.846 | 0.400 | 0.908 | 0.975 | 2.1 h | 负；停止 |
| **E3-O3-R1** | 19 / 69 | **4.340** | 0.308 | 0.810 | 0.946 | 0.98 h | 负；coord/EMD 权重过强，停止 |
| **E3-O3-R2** | — | **3.895** | 0.556 | 0.822 | 0.908 | ~0.2 h | 负；仅 LCA 略好，L/R/N/RCA 变差 |
| **E3-O3-R3** | — | **2.788** | 0.397 | 0.930 | 0.987 | <0.1 h | 负；R 略好，L/LCA/RCA 变差 |

- O4a：O3 + 16³ attention；RCA 3.41 → 8.49，attention 有害。
- O4b：O3 + Mamba-2；稳态 46.7 s/epoch，比 O3 fold0 差 0.096，仅与 O2a fold0 持平。
- O5：六向 Hilbert + 可学习权重；8 层 `scan_logits` softmax 全在 0.164–0.169（均匀 0.1667），
  没有选择任何朝向；多出的三个序只是稀释三向均值。
- R1 降权诊断（`logs/20261214_183709`，25 ep，w_coord=0.002 / w_emd=0.05）：ep14/19/24 =
  3.862 / 3.592 / 3.425（O3 同 epoch 3.856 / 3.664 / 3.346）；不再崩，但无增益。
  诊断是 25-epoch cosine（ep24 lr=0），不是完整 300-epoch schedule。
- R2（O3 fold0 粗点 + 64³ patch 1.0 mm heatmap refiner）：base 2.744 → refined 3.895；
  SDR@2 0.435→0.556 提高，但 SDR@5 0.924→0.822、SDR@10 0.987→0.908 变差；
  仅 LCA 2.48→2.45 略好，L/R/N/RCA 均变差；说明 refiner 只在少数点有效，整体不可用。
- R3（O3 粗点 + 两两距离/三视角/置信度 → 2 层 MLP，out-of-fold 训练）：base 2.744 →
  refined **2.788**；SDR@5 0.924→0.930 略升，SDR@2 0.435→0.397 下降；仅 R 3.17→3.08
  略好，L/LCA/RCA 变差；整体无增益。
- R4（O3 + 120 mm ROI 裁剪后再走 Hilbert，**3 折**）：2.720 / 2.611 / 2.871 →
  **2.73 ± 0.13 / SDR@5 0.907**（总 6.2 h）；逐点 L 2.54 / R 2.90 / N 2.51 / LCA 2.74 / RCA 2.97。
  vs O3 3 折 2.64 / 0.924：**差 0.09 mm、SDR@5 差 0.017，所有点均略差**；fold0 的“略好”是单折假象。
  **R4 判负，停止。**

### 6.5 结果解读

1. **SimSiam 比 SimMIM 好 0.35 mm（E3 3.02 → E3-SS 2.67）**，目标比分支更关键。
2. **双分支没有超过单分支**：E3-SS = E3-M-SS = 2.67；E3 3.02 < E3-M 2.78。
3. **Hilbert-only ~4.9 mm**，与 SSL 目标无关；局部细节必须靠 Merlin。
4. **O1 参数恢复无增益**（3.03），**O2 融合只救回大分支一部分**（O2b 2.82 vs O1 3.03）。
5. **O3 是唯一正结果**：相对 O2a 三折全改善（−0.14），但相对 E3-SS 仅 −0.03，fold 2 反而 +0.044。
6. **O3 的优势小于折间方差**：fold 0/1/2 = 2.741 / 2.673 / 2.508；n=3 下不能声称显著。
7. **O4/O5 说明继续改扫描朝向或换块已到头**；下一步应改训练目标/局部细化。
8. **O6 继续 SimSiam 不稳定**：fold0 2.613 略好于 O3 fold0 2.741，但 fold1 3.085 明显更差，
   3 折均值 2.74；没有理由把基座从 O3 切到 O6。
9. **R1 当前权重下明显有害**：4.340 mm，比 O3 fold0 差 1.60；coord/EMD 可能过强，
   需降权重诊断或放弃。
10. **R2 简单 ROI refiner 不可用**：3.895 vs base 2.744；仅 LCA 2.45（−0.03）略好，
    L/R/N/RCA 均变差。refiner 的验证集 L/R 偏移 std ~6 mm，泛化不足；
    在训练集上能跟踪平移，但换病例后过拟合。
11. **R3 5 点几何 refiner 也无增益**：2.788 vs base 2.744；仅 R 略好，L/LCA/RCA 变差；
    说明 O3 的坐标几何误差主要来自图像信息缺失/检测错误，纯坐标后处理救不了。
12. **R4 ROI 裁剪 3 折无增益**：2.73 ± 0.13 vs O3 2.64 ± 0.12；SDR@5 0.907 vs 0.924；
    逐点全部略差。fold0 的 MRE 略好（2.720 vs 2.741）是单折假象，3 折判负。
13. **E3-O3-HP（enc_lr=3e-5 + wd=1e-4）成为当前最佳**：2.62 ± 0.06 / SDR@5 0.929，
    比默认 O3 2.64 好 0.02、方差减半；逐点 L/R/N 改善，LCA/RCA 变差；
    3 折均 2.557–2.663，是目前最稳定配方。

### 6.6 SOTA 对比表（任务：3D CTA 主动脉瓣 5 点 landmark 定位）

**任务定义**：3D CTA 主动脉瓣 **5 点 landmark 检测**（L / R / N / LCA / RCA，热图回归；
指标为 3 折 MRE 与 SDR@5）。

**对比模型与最终模型：**

| 类别 | ID | 模型 / 预训练 | 参数量 | MRE (mm) | SDR@5 |
|---|---|---|---|---|---|
| 基线 | E0 | SegResNetDS scratch | — | 3.23 ± 1.53 | 0.932 |
| 基线 | E2 | Merlin release | 124.9M | 2.89 ± 0.38 | 0.924 |
| 基线 | B1 | BasicUNet3D scratch | 5.7M | 3.59 ± 1.38 | 0.913 |
| 基线 | B2 | SegResNet3D scratch | 4.7M | 4.07 ± 3.00 | 0.922 |
| 基线 | B3 | UNETR3D scratch（未调参） | 10.9M | 9.03 ± 3.49 | 0.813 |
| 基线 | B4 | Merlin scratch | 124.9M | 3.40 ± 0.38 | 0.894 |
| 基线 | B5 | Dual scratch | 126.8M | 3.22 ± 0.62 | 0.888 |
| **最终** | **E3-O3-HP** | **Dual（multi 融合 + 三向 Hilbert + FUE）+ SimSiam + HP** | **126.97M** | **2.62 ± 0.06** | **0.929** |

注：所有数字同折、同 420 例、同评估协议。E3-M / E3-M-SS / E3 / E3-SS / E3-H / E3-H-SS
以及 O1/O2a/O2b/O3/O6/R4、单折 O4/O5/R1–R3 都属于调优过程的中间工程对照，不列入 SOTA 表；
详见 §7.1/§7.6。

---

## 7. 优化方案：历史、文献与后续路线

### 7.1 已执行路线

| ID | 改动 | 参数 | 结果 | 结论 |
|---|---|---|---|---|
| O1 | Hilbert dims 16/32/64/128 → 48/96/192/384 | 140.71M | 3.03 ± 0.21 / 0.904 | 容量不是瓶颈 |
| O2a | E3-SS 编码器 + multi gated 融合 | 126.97M | 2.78 ± 0.06 / 0.918 | 不如 E3-SS；方差小 |
| O2b | O1 编码器 + multi 融合 | 140.97M | 2.82 ± 0.11 / 0.914 | 比 O1 好 0.21，仍不够 |
| **O3** | **O2a + 三向 Hilbert + FUE** | **126.97M** | **2.64 ± 0.12 / 0.924** | **唯一正结果；仅好 0.03** |
| O4a | O3 + 16³ self-attention | 127.27M | 3.765（fold0） | 负；RCA 崩 |
| O4b | O3 + Mamba-2 | 126.86M | 2.837（fold0） | 负 |
| O5 | O3 + 六向 Hilbert + 可学习权重 | 126.97M | 2.846（fold0） | 负；权重均匀 |
| O6 | O3 + SimSiam 继续预训练 | 126.97M | 2.74 ± 0.30 / 0.917 | 未超过 O3；基座仍 O3 |
| **E3-O3-R1** | O3 + soft-argmax 坐标 L1 + axis-sliced EMD | 126.97M | 4.340（fold0） | 负；权重可能过强，停止 |
| **E3-O3-R2** | O3 粗点 + 64³ patch 1.0mm heatmap refiner | +refiner | 3.895（fold0） | 负；仅 LCA 略好，停止 |
| **E3-O3-R3** | O3 5 点几何 + MLP refiner（out-of-fold 训练） | +MLP | 2.788（fold0） | 负；仅 R 略好，停止 |
| **E3-O3-R4** | O3 + 120mm 瓣膜 ROI 裁剪后走 Hilbert | 126.97M | 2.73 ± 0.13 / 0.907 | 负；3 折均不如 O3，停止 |

**O3 实现**：三向 Hilbert 序 = 基础序 + 坐标循环旋转 `(x,y,z)→(y,z,x)/(z,x,y)`，
三个序共享同一 Bi-Mamba v3，输出取均值；FUE 按 SegMamba 公式
`z·(2−u), u=−p log p, p=σ(mean_c z)` 作用于四级 Hilbert skip。
`--o3` 要求 `--arch dual --fusion multi`；E3-SS `encoder_dual.pth` 可 strict 回载。

**O6 结果**：`ssl.py --o3`，从 E3-SS 继续 100 ep × 100 iter；SSL **4.9 h**（177 s/epoch，
loss −0.9886，`logs/20261213_213847`）。下游 3 折：2.613 / 3.085 / 2.533 →
**2.74 ± 0.30 / 0.917**（6.0 h，`20261214_023454` / `045946` / `061218`）。
fold0 略好、fold1 明显差，**没有理由把基座从 O3 切到 O6**；R1–R5 仍基于 O3。

**E3-O3-R1 实现（2026-12-14）**：在 O3 上只改损失，不改模型/数据/recipe。
新增 `--w-coord`（GT 邻域局部 soft-argmax 坐标 L1，mm）和 `--w-emd`
（axis-sliced EMD：三轴边际的 1D Wasserstein-1，按空间对角线归一化）。
坐标窗口以 GT 为中心（无峰时 loss≈0，不会用早期乱峰给错梯度）；existence mask 只取 +1。
smoke（4 epoch）：coord 0.005 → 1.40 mm，emd 0.140 → 0.138，loss 0.943 → 0.771。
**fold0 结果：4.340 mm / SDR@5 0.810**（最佳 ep19，早停 69，0.98 h；`logs/20261214_121622`），
比 O3 fold0 2.741 **差 1.60 mm**，RCA 6.52；当前权重下**明显有害，停止补折**。
说明：coord/EMD 的权重（0.01 / 0.2）可能过强，或 GT 邻域 soft-argmax 与 heatmap 目标冲突；
若要继续，应先降权重（如 0.002 / 0.05）做 10 epoch 诊断，而不是直接补 3 折。

**R1 降权诊断（2026-12-14，`logs/20261214_183709`，10→25 epoch）**：`w_coord=0.002`、`w_emd=0.05`。
ep9 12.83（原 R1 14.74，O3 11.53）；续到 ep25 后：
ep14 **3.862**（O3 3.856）、ep19 **3.592**（O3 3.664）、ep24 **3.425**（O3 3.346）；
ep24 SDR@5 0.854（O3 0.873）。降权后不再崩，但也没有超过 O3，基本持平/略差。
注意诊断用 25-epoch cosine（ep24 lr=0），O3 在 ep24 仍是 lr≈2e-4；两者不是同一 schedule 的公平比较。
若要判 R1，需要完整 300-epoch fold0（约 2.5 h）；否则建议停 R1、转 R2。

**E3-O3-R2 实现与结果（2026-12-14）**：`valve_train/refine.py`。
- precompute：从 release 原始 CT 裁 96³ patch（1.0 mm 各向同性，GT 为中心），fold0 train 123 例
  约 95 s，缓存 `WORK/refine/fold0/patches`。
- refiner：64³ patch → 5 通道 heatmap（MONAI BasicUNet），GT 邻域 jitter ±4 mm，
  σ=1.5 mm，80 epoch，约 4 min。训练集 98 例 / 470 patch，验证 25 例 / 121 patch。
- eval：O3 fold0 best.pth 出粗点 → 以粗点为中心裁 64³ patch → refiner → 64³ heatmap 峰值
  偏移；`logs/r2_eval.json`，约 2 min。
- 第一次用全局坐标回归（5 层 CNN + landmark embedding）：refined **7.345 mm**，不可用；
  改成 patch 内 heatmap refiner 后 refined **3.895 mm / SDR@5 0.822**（base O3 fold0 2.744 /
  0.924）。SDR@2 0.435→0.556 变好，但 SDR@5/10 变差；仅 LCA 2.48→2.45 略好，
  L/R/N/RCA 均变差。refiner 验证集 L/R 偏移 std ~6 mm，泛化不足。
- 结论：**简单 64³ ROI refiner 不可用，R2 判负，停止**；不再补 3 折。

**E3-O3-R3 实现与结果（2026-12-14）**：`valve_train/graph_refine.py`。
- extract：fold0 train 的 O3 预测来自 fold1/fold2 模型（63+60=123 例，out-of-fold，无泄漏）；
  fold0 val 来自 fold0 模型（67 例）。保存 world 坐标、GT、existence、heatmap 峰值置信度。
- 特征：5 点相对质心坐标（15）+ 两两距离（10）+ 10 个三元组的三视角角度（30）+
  置信度（5）+ mask（5）= 65 维；MLP 65→128→128→15，末层零初始化。
- 训练：smooth L1 + 0.1 pairwise distance 一致性；300 epoch；内部 val（每 5 例留 1）最好
  2.663 @ep30；98 例训练 / 67 例评估。
- 结果：base 2.7445 → refined **2.7884**；SDR@5 0.924→0.930，SDR@2 0.435→0.397；
  逐点：L 2.19→2.26 / R 3.17→3.08 / N 2.49→2.50 / LCA 2.48→2.64 / RCA 3.41→3.47。
- 结论：**R3 无增益，判负，停止**；纯坐标后处理救不了检测错误。`logs/20261214_203436`。

**E3-O3-R4 实现（2026-12-14）**：`--r4`，**ROI 裁剪后再走 Hilbert** 的版本。
- ROI：固定 120 mm 立方体，中心为输入体素中心（112,112,80），half=(40,40,20) vox
  （1.5/1.5/3.0 mm）。统计 906 个 GT 点相对中心最大半径 47.1 mm，120 mm ROI 覆盖 100%；
  只依赖预处理裁剪约定，无 GT 泄漏，也不需要 first-pass 预测。
- Hilbert 分支：224×224×160 不再整卷 trilinear 到 128³，而是 ROI 120 mm 立方体采样到 128³
  （有效 ~0.94 mm 各向同性，原整卷 128³ 约 2.6/2.6/3.75 mm）；仍三向 Hilbert + FUE。
- Merlin 分支保持整卷；`_roi_align` 把 ROI 特征用 grid_sample 映射回全卷解码器网格
  （ROI 外为 0），再进 GatedFusion。参数仍 **126.97M**，E3-SS ckpt strict 回载通过。
- smoke：loss 0.9151，50.1 s/epoch；fold0 于 **20:41** 起跑。
- **3 折完成：2.73 ± 0.13 mm / SDR@5 0.907**（2.720 / 2.611 / 2.871；6.2 h；
  `logs/20261214_204117` / `20261214_232539` / `20261215_030303`）。
  vs O3 3 折 2.64 / 0.924：MRE +0.09、SDR@5 −0.017；逐点 L 2.54 / R 2.90 / N 2.51 / LCA 2.74 /
  RCA 2.97（O3：2.46 / 2.84 / 2.48 / 2.61 / 2.81），**全部略差**。
  fold0 的 MRE 2.720 只是单折领先；fold1 2.611 好、fold2 2.871 差，3 折平均仍负。**R4 判负，停止。**

**O4/O5 实现**：
- `--o4`：stage2（16³，4096 token）后 1 个 4-head attention + MLP，零初始化。
- `--o4-mamba2`：O3 + Mamba-2（无 attention），每序正/反各一次；只加载 downsample/GSC/MLP。
- `--o5`：六个坐标置换 + 每层 `scan_logits` softmax 权重，初始等权。

### 7.2 经验总结

1. **容量不是瓶颈**：O1 加 8.5× Hilbert 参数，结果更差。
2. **融合方向对，但增益有限**：O2b 比 O1 好 0.21；O2a 仍不如 E3-SS。
3. **三向 Hilbert + FUE 有效但幅度小**：O3 比 O2a 三折全改善（−0.14），比 E3-SS 仅 −0.03。
4. **扫描朝向不是瓶颈**：O5 六向负，权重均匀；文献的 Mamba 扫描研究也认为简单扫描常够用。
5. **换块不是瓶颈**：O4a attention / O4b Mamba-2 均负。
6. **RCA 是主短板**：O3 RCA 2.81；TAVI 文献也报告 RCA 高度最难。
7. **不能再用单折小差异下结论**：fold 间方差 ±0.12，n=3 时 0.03–0.05 的差异没有统计意义。
8. **继续 SSL 不是稳定增益**：O6 2.74，fold1 3.085；O3 仍是更稳的基座。
9. **R1 损失不能直接叠**：coord 0.01 + EMD 0.2 让 fold0 从 2.741 掉到 4.340；
   先降权重做小规模诊断，不能直接上 3 折。
10. **R2 ROI refiner 不是“裁 patch 再训个小 U-Net”这么简单**：当前 98 例训练数据下，
    refiner 在训练集能跟踪平移，但换病例后 L/R 偏移 std ~6 mm；仅 LCA 略好，整体 3.895 负。
11. **纯坐标后处理（R3）也无效**：2.788 vs 2.744；O3 的主要误差是检测/图像层面的错，
    不是 5 点几何约束能修正的。连续三个后处理路线（R1/R2/R3）均已判负。
12. **R4 ROI 裁剪 3 折判负**：2.73 vs O3 2.64；fold0 的 2.720 是单折假象。
   提升 Hilbert 输入分辨率也没有带来稳定增益。

### 7.3 文献调研

#### A. Mamba / 混合架构

| 方向 / 方法 | 核心 | 对本项目的启示 | 文献 |
|---|---|---|---|
| SegMamba（MICCAI 2024） | TSMamba：GSC + 三向 Mamba；FUE 过滤 skip 不确定性 | 我们只保留 GSC + Bi-Mamba；O3 已补三向 + FUE | [arXiv:2401.13560](https://arxiv.org/abs/2401.13560) · [code](https://github.com/ge-xing/SegMamba) |
| U-Mamba（2024） | CNN 编码器 + Mamba bottleneck | 与 dual 同构；CNN + Mamba 是稳妥组合 | [code](https://github.com/bowang-lab/U-Mamba) |
| Swin-UMamba（MICCAI 2024） | ImageNet 预训练 + Mamba，强调初始化 | 初始化是杠杆；Hilbert 分支目前只靠 E3-SS/O6 | [code](https://github.com/JiarunLiu/Swin-UMamba) |
| Mamba-UNet（2024） | 纯 Mamba U-Net | 纯 Mamba 细节弱；与 E3-H 4.83 一致 | [code](https://github.com/ChrisWangYB/Mamba-UNet) |
| DM-SegNet（2025） | 多尺度融合 Mamba decoder + 四向扫描 | 对应 O2 的多尺度融合缺口 | [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S009784932500175X) |
| HMC-Transducer（2026） | 分层 Mamba-CNN + 每级 gated fusion | 每级融合优于单点 bottleneck | [npj Digital Medicine](https://link.springer.com/article/10.1038/s41746-026-02361-7) |
| GALR（2025） | 多尺度 dual-attention Mamba + CNN refinement | 边界细化；对 landmark 局部精度可能有帮助 | [IEEE](https://xplorestaging.ieee.org/document/11357217) |
| Hilbert-Mamba / HMCA | Hilbert 展平 + Mamba + 跨注意力 | 验证 Hilbert 路线；HMCA 可借鉴分支融合 | [arXiv:2512.24013](https://arxiv.org/abs/2512.24013) |
| Jamba / Samba / Zamba / Hymba | SSM 与 Transformer 1:5–1:8 交错 | 大模型才需要；2786 例不适合直接照搬 | [Jamba](https://arxiv.org/abs/2403.19887) · [Samba](https://arxiv.org/abs/2406.07522) · [Zamba](https://arxiv.org/abs/2405.16712) · [Hymba](https://arxiv.org/abs/2411.13676) |
| Rad-JEPA 3D | H-Mamba + JEPA，12 万 CT | 3D 基础模型方向；算力高 | [arXiv:2607.26196](https://arxiv.org/abs/2607.26196) |
| AAMamba | ROI-guided bidirectional Hilbert scanning，token 选择 | **增量在 ROI/token 选择，不是更多朝向** | [OpenReview](https://openreview.net/forum?id=F32Cp3C4j4) |
| Mamba 扫描系统研究（2025） | 单/双/Tri-scan 对比 | 简单扫描常够用；Tri-scan 只在困难案例更好 | [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0031320325013640) |

#### B. 3D landmark / TAVI / SSL

| 方向 | 关键结论 | 可迁移做法 | 文献 |
|---|---|---|---|
| EMD-Regularized Heatmap（MICCAI 2026） | EMD 正则 1.77 mm vs SSE 2.30 / CE 2.35 | 加 distance-weighted EMD + 坐标约束 | [paper](https://papers.miccai.org/miccai-2026-sat/PIPPI_016.html) |
| BrainSignsNET（2025） | 3D soft-argmax 解码 23 个脑 landmark | 训练加 soft-argmax 坐标 L1 | [medRxiv](https://www.medrxiv.org/content/10.1101/2025.07.31.25332457v1.full) |
| landmarker 工具包（2025） | 支持 static/adaptive heatmap + local soft-argmax | 参考解码/回归实现 | [SoftwareX](https://www.sciencedirect.com/science/article/pii/S2352711025001323) |
| 下颌骨 CT 两阶段（2025） | 3D U-Net 两阶段，MAE 1.40 ± 1.04 mm | 粗定位 → ROI patch 细化 | [CMPB](https://www.sciencedirect.com/science/article/pii/S0169260725005292) |
| 口腔颌面 multistage（2025） | global–local 多阶段 + landmark attention | 两阶段/多阶段 ROI | [IEEE](https://ieeexplore.ieee.org/document/11007031) |
| Attention Voting（MICCAI 2026） | alignment → coarse → fine 三阶段 | 3D 头影测量式级联 | [paper](https://papers.miccai.org/miccai-2026-sat/paper/ODIN_006.pdf) |
| 胸片结构关系（2026） | heatmap → soft-argmax → GNN + 对称/顺序先验 | 5 点 graph refiner | [MDPI](https://www.mdpi.com/2079-9292/15/3/589) |
| 主动脉瓣 GNN（MICCAI 2026） | 用 GNN 建模瓣膜 morphometry 关系 | 5 点距离/角度先验 | [paper](https://papers.miccai.org/miccai-2026/paper/5465_paper.pdf) |
| TAVI-PREP（JACC 2023） | RCA 高度误差最大 | 重点做 RCA 的 ROI/refine | [JACC](https://www.jacc.org/doi/10.1016/j.jacc.2023.09.395) |
| FORSSMANN（2023） | 两阶段 nnU-Net 定位 hinge / LCA/RCA ostia | 两阶段 TAVI 流程 | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10507199/) |
| FM-HCT（Nature BME 2026） | 36 万头颈 CT：DINO 全面优于 MAE | 若做新 SSL，DINO/JEPA 优于继续 SimSiam；但算力高 | [Nature](https://www.nature.com/articles/s41551-026-01668-w) |
| SPECTRE（CVPR 2026） | DINO 自蒸馏 + SigLIP | 3D CT 基础模型方向 | [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Claessens_Scaling_Self-Supervised_and_Cross-Modal_Pretraining_for_Volumetric_CT_Transformers_CVPR_2026_paper.html) |
| 3DINO（npj Digital Medicine 2025） | 通用 3D SSL 框架 | 可参考 DINO-style 预训练 | [npj](https://www.nature.com/articles/s41746-025-01668-w) |

#### C. 调研结论

1. **扫描方向不是瓶颈**：O5 负 + 2025 扫描研究 + AAMamba 的 token 选择路线，都说明
   “再加朝向”没有意义；如果还要做 Hilbert，应该做 **ROI-guided token 选择**。
2. **RCA 的局部细节是主短板**：TAVI 文献一致报告 RCA 最难；两阶段 ROI 是主流。
3. **训练目标与 MRE 错位**：当前只监督 heatmap；soft-argmax 坐标 L1 + EMD 是最便宜的补丁。
4. **5 点解剖关系可用轻量 graph 建模**：胸片/主动脉瓣 GNN 都有证据。
5. **SSL 再往上要换目标**：DINO/JEPA 有证据，但单卡成本高；O6 的 SimSiam 已判负，
   DINO/JEPA 仍后置，先做 R1/R2。
6. **不建议**继续做：更多 Hilbert 朝向、Mamba-2 换块、16³ self-attention、纯 TTA。

### 7.4 后续路线：E3-O3-R1–R5

> **O6 已判负（2.74 > 2.64），基座确定为 O3。** 后续优化编号统一为
> **E3-O3-R1 … E3-O3-R5**；方法本身仍可与后续更强基座组合。

| 优先级 | ID | 做法 | 依据 | 预期 / 成本 |
|---|---|---|---|---|
| P0 | **E3-O3-R1** | 基座 + 局部 soft-argmax 坐标 L1 + distance-weighted EMD 正则 | EMD 1.77 vs SSE 2.30；soft-argmax 可微 | fold0 **4.340 负**；需降权重重试或放弃 |
| P1 | **E3-O3-R2** | 基座粗点 → 每点 ROI patch（64³/96³，1.0–1.5 mm）→ 共享 3D refiner | 下颌骨 1.40 mm；TAVI 两阶段；RCA 最难 | fold0 **3.895 负**；简单 refiner 泛化不足 |
| P1 | **E3-O3-R3** | 基座 5 点 + 两两距离/角度 → GNN/MLP refiner | 胸片/主动脉瓣 GNN | fold0 **2.788 负**；纯坐标后处理无增益 |
| P2 | **E3-O3-R4** | ROI-guided Hilbert token 选择（ROI 裁剪/筛选后再 Hilbert） | AAMamba；Mamba 扫描研究 | 3 折 **2.73 负**；停止 |
| P3 | **E3-O3-R5** | DINO-style multi-crop / JEPA | FM-HCT / SPECTRE / 3DINO | 算力很高；后置 |

#### R1：soft-argmax + EMD

- 只在 GT 附近窗口做 soft-argmax，避免全卷 softmax 数值问题；坐标换算到 mm 后加 L1。
- EMD 用 distance-weighted 版本（λ≈0.2），保留现有 MSE/Dice/Wing。
- 成功线：相对基座 fold0 至少 −0.05～−0.08 mm。

#### R2：两阶段 ROI refiner

- 基座出 5 个粗点 → 每点裁 64³/96³ patch → 重采样 1.0–1.5 mm → 共享 3D refiner
  （landmark embedding）回归单点 heatmap/offset。
- 训练时同时用 GT 中心和预测中心裁 patch；训练集初始点用 out-of-fold 预测，避免泄漏。
- 成功线：相对基座 fold0 至少 −0.12 mm，且 RCA ≤2.5。

#### R3：5 点 graph refiner

- 输入 5 点坐标 + 两两距离/角度 + 热图峰值置信度；2 层 GNN/MLP 输出 offset。
- 损失：L1 + 距离/角度一致性；训练样本用基座 out-of-fold 预测。
- 成功线：相对基座 fold0 至少 −0.05 mm。

#### R4：ROI-guided Hilbert

- 用基座粗热图或主动脉根分割生成 soft ROI；只对 ROI token 做 Hilbert 展平/扫描，
  或先裁 ROI 立方体再走 Hilbert。仍是 Hilbert 扫描，不引入 Z-order/Morton。
- 前置条件：R2 证明 ROI/局部细节确实是瓶颈。

#### R5：DINO / JEPA

- DINO 在 36 万头颈 CT 上优于 MAE，但约 1 周 / 4×A100；单卡不现实。
- O6 的 SimSiam 已判负；R1–R4 也均负，R5 仍然后置。

### 7.5 执行顺序与判定

1. **E3-O3-R1**：fold0 4.340 负；降权 25 ep 诊断也无增益；停（除非跑完整 300 ep）；
2. **E3-O3-R2**：fold0 3.895 负；简单 64³ ROI refiner 泛化不足，停；
3. **E3-O3-R3**：fold0 2.788 负；纯坐标后处理无增益，停；
4. **E3-O3-R4**：3 折 **2.73 ± 0.13 / 0.907**（2.720 / 2.611 / 2.871），不如 O3 2.64；停；
5. **E3-O3-R5**：最后，且需要多卡/长时间预算。
6. **R1–R4 全部判负**：后处理与 ROI 裁剪路线走完，下一步转 E4 分割或重新考虑 O3 检测上限。

判定统一：先 1 折筛选；R1/R3 相对当前基座 fold0 至少 −0.05～−0.08 mm、R2 至少 −0.12 mm
才算有信号，再补 3 折；否则停止该路线。不要一次上多个变量。

> **代码状态（2026-12-15）**：R1–R4 与 O4–O6 均为历史实验，相关代码/参数已移除；
> 当前仓库代码回退到 O3（git `11a83f6`），只保留 `--o3 --fusion multi`。
> 本节及 §7.1–7.4 仅作为实验记录，不再对应可运行参数。

### 7.6 O3 超参数搜索（2026-12-15 起）

架构固定为 **O3（`--o3 --fusion multi`）+ E3-SS 编码器**，只调下游超参数；
先用 fold0 筛选（基线 O3 fold0 **2.741**），最优配置再补 fold 1/2。

**Round 1（fold0，全部完成，2026-12-16 02:14）**：

| 配置 | 改动 | run 目录 | 最佳/早停 | MRE | SDR@2 | SDR@5 | SDR@10 | 结论 |
|---|---|---|---|---|---|---|---|---|
| 基线 O3 | — | `20261212_093244` | 129/179 | 2.741 | 0.441 | 0.921 | 0.987 | — |
| lr1e-4 | `--lr 1e-4` | `20261215_123748` | 89/139 | 2.911 | 0.416 | 0.908 | 0.978 | 负 |
| lr4e-4 | `--lr 4e-4` | `20261215_143549` | 129/179 | 3.146 | 0.527 | 0.924 | 0.968 | MRE 负 |
| **enc3e-5** | `--enc-lr 3e-5` | `20261215_170937` | 139/189 | **2.712** | 0.479 | **0.924** | 0.984 | 略好（−0.029 / +0.003） |
| wing1 | `--w-wing 1.0` | `20261215_195227` | 99/149 | 2.974 | 0.429 | 0.914 | 0.975 | 负 |
| **wd1e-4** | `--wd 1e-4` | `20261215_220146` | 124/174 | **2.707** | 0.470 | 0.914 | 0.978 | MRE 最好（−0.034），SDR@5 降 |
| aug-strong | `--max-rot 0.2 --max-trans 8 --max-scale 0.15` | `20261216_002951` | 74/124 | 2.989 | 0.454 | 0.902 | 0.962 | 负 |

- 总耗时约 13.6 h；driver 记录：`logs/hp_driver.log`、`logs/hp_runs.tsv`。
- **结论**：lr 1e-4 / 4e-4、wing 1.0、aug-strong 均变差；只有 `enc_lr=3e-5` 和 `wd=1e-4`
  在 fold0 上 MRE 略好 ~0.03，但都没达到 ≤2.65，且 SDR@5 没同步改善（enc3e-5 持平、wd1e-4 降）。
  差异在折间噪声内，当前最优配置仍是默认 O3 或待 3 折确认 enc3e-5 / wd1e-4。
- 为支持 aug 配置，`train.py` 暴露 `--max-rot / --max-trans / --max-scale`，默认值与旧配方一致。
- 下一轮候选：`enc3e-5 + wd1e-4` 组合、`sigma`、或对 enc3e-5 / wd1e-4 直接补 fold1/2。

**Round 2：`enc_lr=3e-5 + wd=1e-4` 3 折（2026-12-16 完成）**：

| 折 | run 目录 | 最佳/早停 | MRE | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `20261216_135054` | 114/164 | 2.654 | 0.441 | 0.930 | 0.990 |
| 1 | `20261216_172328` | 64/114 | 2.663 | 0.467 | 0.921 | 0.980 |
| 2 | `20261216_190223` | 89/139 | 2.557 | 0.471 | 0.938 | 0.979 |
| **均值 ± std** | | | **2.62 ± 0.06** | **0.460 ± 0.016** | **0.929 ± 0.009** | **0.983 ± 0.006** |

- 总用时 6.9 h（3.2 / 1.6 / 2.1 h）；逐点 MRE：L 2.39 / R 2.71 / N 2.40 / LCA 2.69 / RCA 2.91。
- vs O3 3 折 2.64 ± 0.12 / 0.924：MRE **−0.02 mm**、SDR@5 **+0.005**、方差从 ±0.12 降到 ±0.06；
  L/R/N 改善（2.46→2.39、2.84→2.71、2.48→2.40），LCA/RCA 变差（2.61→2.69、2.81→2.91）。
- **3 折结论：采用 `enc_lr=3e-5 + wd=1e-4` 作为 O3 最佳下游配方（E3-O3-HP）**；
  优势幅度仍小（0.02 vs O3，0.05 vs E3-M-SS），但在所有 3 折臂中均值与 SDR@5 均为最佳。

### 7.7 E4 分割（O3 编码器，2026-12-16 → 2026-12-17 完成）

- 目标：主动脉根（root，整卷）+ 钙化（calc，patch 64×64×32 + 滑窗），3 折；
  对照归档 E4 基线：root Dice **0.948**、calc 滑窗 Dice **0.687**（不退化线）。
- 模型：O3（`--arch dual --fusion multi --o3`）+ E3-SS 编码器初始化；
  E4 沿用原分割配方（`enc_lr=1e-5`、`wd=1e-5`、batch 2、300 epoch、root 整卷；calc
  `--patch 64,64,32 --w-bce 0.1 --sw --val-interval 20`），不套用 landmark 的 E3-O3-HP。
- 顺序：root fold 0/1/2 → calc fold 0/1/2；全部完成（`logs/e4_driver.log`：`E4 all done 2026-12-17 20:00:21`）。
- 记录：`logs/e4_driver.log`、`logs/e4_runs.tsv`；每个 run 有 `best.pth` / `last.pth` / `log.csv` / `stdout.log`。

**结果**：

| 任务 | fold | run 目录 | best ep | Val Dice | Val IoU |
|---|---|---|---|---|---|
| root | 0 | `logs/20261216_224428` | 94 | 0.9434 | 0.8941 |
| root | 1 | `logs/20261217_004903` | 214 | 0.9509 | 0.9071 |
| root | 2 | `logs/20261217_044509` | 104 | 0.9516 | 0.9086 |
| **root 3 折** | | | | **0.9486 ± 0.004** | **0.9033** |
| calc | 0 | `logs/20261217_070051` | 79 | 0.4151 | 0.3036 |
| calc | 1 | `logs/20261217_093433` | 299 | 0.7341 | 0.6081 |
| calc | 2 | `logs/20261217_145259` | 239 | 0.6820 | 0.5674 |
| **calc 3 折** | | | | **0.6104 ± 0.140** | **0.4930** |

**对照与判断**：
- **root**：0.9486 vs 基线 0.948，**+0.0006，持平**（3 折 0.9434/0.9509/0.9516）；root 分割已近饱和。
- **calc**：0.6104 vs 基线 0.687，**−0.0766，未超过基线**；且折间方差极大。
  fold1 0.7341（比基线 +0.047）、fold2 0.6820（−0.005），但 fold0 仅 0.4151 且验证在
  ep79 后从 0.4151 掉到 0.1464（ep99）、0.0010（ep119），训练 loss 仍约 0.29–0.31，
  属于明显不稳定的塌缩；需要时单独重跑 calc fold0 或检查 calc 配方（pos_weight / 学习率）后再定论。
- E4 结论：O3 编码器对 root 无增益，对 calc 3 折均值未超原基线；分割不作为当前模型的强项。
- **后续约束（2026-12-17）**：分割只保留 **root** 任务，calc 不再跑新实验（代码/脚本保留仅用于复现）。

### 7.8 消融实验计划（最终模型 E3-O3-HP，2026-12-16 定）

**最终模型**：E3-O3-HP = O3（dual + multi-scale gated 融合 + 三向 Hilbert + FUE）
+ E3-SS SimSiam 预训练编码器 + HP（`--enc-lr 3e-5 --wd 1e-4`）。
**原则**：消融时除被消融项外，其余全部与 E3-O3-HP 相同（同折、同 420 例、同 HP、同预训练）；
先 fold0 筛选，再补 3 折。

**已准备代码开关**：
- `--no-fue`：O3 去掉 FUE（保留三向 Hilbert）
- `--no-tri`：O3 去掉三向扫描（退回 bi-scan，保留 FUE）
- `--fusion multi` 与不传 `--o3` 组合即 O2a（multi 融合 + bi-scan + 无 FUE）
- `ssl.py --o3`：O3 架构做 SimMIM 预训练（用于目标对照 E3-O3-MIM）

**核心消融（只做这 3 个，均为 3 折）**：

| ID | 改动（相对 E3-O3-HP） | 目的 | 3 折成本 |
|---|---|---|---|
| **A1 E3-M-SS-HP** | 只用 Merlin 单分支 + SimSiam，仍用 HP | 双分支/Hilbert 分支是否真有贡献（同 HP 下对照） | ~6–7 h |
| **A2 E3-SS-HP** | Dual + bottleneck 融合 + SimSiam + HP | 隔离 multi-scale 融合（A1 vs A2 看双分支；A2 vs A3 看融合） | ~7 h |
| **A3 E3-O2a-HP** | Dual + multi 融合 + bi-scan + 无 FUE + HP | 隔离三向 Hilbert + FUE（A3 vs E3-O3-HP） | ~7 h |

> 暂不安排的扩展消融（若审稿需要再补）：FUE/tri 单独拆解（`--no-fue` / `--no-tri` 开关已留）、
> O3-MIM 目标对照（`ssl.py --o3` 已留）、O1 容量对照（E3-O1-HSS / E3-O1-MIM）。

**命令（fold N）**：

```bash
# A1 Merlin-only + HP（复用归档 E3-M-SS 编码器）
ARCH=merlin bash run_train.sh --grid merlin --fold N --adabn \
  --merlin-ckpt logs/20261125_184020/encoder.pth --enc-lr 3e-5 --wd 1e-4
# A2 Dual bottleneck + HP
bash run_train.sh --grid merlin --fold N --arch dual --adabn \
  --merlin-ckpt logs/20261208_235341/encoder_dual.pth --enc-lr 3e-5 --wd 1e-4
# A3 O2a + HP（multi 融合，无 tri/FUE）
bash run_train.sh --grid merlin --fold N --arch dual --adabn --fusion multi \
  --merlin-ckpt logs/20261208_235341/encoder_dual.pth --enc-lr 3e-5 --wd 1e-4
```

**建议顺序**：E4 跑完后按 A1 → A2 → A3 顺序做 3 折；这三个对照覆盖最终模型
“双分支 / 多尺度融合 / 三向 Hilbert + FUE”三项核心贡献。

**进度（2026-12-21）**：**A1、A2、A3 全部完成（3 折）**。核心消融结论见下方各臂结果。

**A1 结果（E3-M-SS-HP，Merlin-only + SimSiam + HP）**：

| fold | run 目录 | best ep | MRE (mm) | SDR@5 | mre_L / R / N / LCA / RCA |
|---|---|---|---|---|---|
| 0 | `logs/20261217_202132` | 154 | 2.606 | 0.914 | 2.08 / 2.76 / 2.58 / 2.40 / 3.22 |
| 1 | `logs/20261217_223042` | 69 | 2.853 | 0.907 | 2.60 / 2.28 / 2.49 / 2.79 / 4.01 |
| 2 | `logs/20261217_234843` | 144 | 2.468 | 0.938 | 2.62 / 2.24 / 2.00 / 2.94 / 2.47 |
| **均值** | | | **2.642 ± 0.195** | **0.920** | SDR@2 0.494 / SDR@10 0.982 |

- 对照 **E3-O3-HP**：2.62 ± 0.06 / SDR@5 0.929（2.654 / 2.663 / 2.557）。
- A1 比最终模型差 **+0.02 mm**、SDR@5 −0.009，折间方差明显更大（fold1 2.853）；
  同 HP 下仅保留 Merlin 单分支时性能接近但略差，说明双分支/多尺度融合/三向 Hilbert+FUE
  的组合贡献较小（与 E3-M-SS ≈ E3-SS 的早期结论一致），但最终模型方差更小。
- 记录：`logs/a1_driver.log`、`logs/ablation_runs.tsv`（fold0 20:21–22:30、fold1 22:30–23:48、
  fold2 23:48–次日 01:58）。

**A2 结果（E3-SS-HP，Dual bottleneck + SimSiam + HP；采用 2026-12-18 22:58–12-19 04:07 重跑）**：

| fold | run 目录 | best ep | MRE (mm) | SDR@2 | SDR@5 | SDR@10 | mre_L / R / N / LCA / RCA |
|---|---|---|---|---|---|---|---|
| 0 | `logs/20261218_225825` | 154 | 2.816 | 0.460 | 0.924 | 0.978 | 2.28 / 2.57 / 2.48 / 2.36 / 4.35 |
| 1 | `logs/20261219_012248` | 89 | 2.724 | 0.467 | 0.911 | 0.974 | 2.45 / 2.86 / 2.57 / 2.83 / 2.90 |
| 2 | `logs/20261219_030350` | 34 | 2.575 | 0.481 | 0.927 | 0.983 | 2.49 / 3.03 / 2.19 / 2.83 / 2.31 |
| **均值 ± std** | | | **2.705 ± 0.122** | **0.469 ± 0.011** | **0.921 ± 0.009** | **0.978 ± 0.005** | L 2.41 / R 2.82 / N 2.41 / LCA 2.67 / RCA 3.19 |

- 对照 **E3-O3-HP**：2.62 ± 0.06 / SDR@5 0.929；A2 差 **+0.085 mm**、SDR@5 **−0.008**、方差更大。
- 对照 **A1**（Merlin-only + HP）：2.642 ± 0.195 / 0.920；A2 均值差 +0.063 mm，SDR@5 +0.001，方差更小
  （A1 vs A2 看双分支/ bottleneck 的贡献，基本持平、A2 更稳但均值未更好）。
- 初跑（2026-12-18 14:56–19:32）3 折 2.655 / 2.695 / 2.432（2.594 ± 0.141 / 0.927）已按判定作废，
  不用于结论；run 目录 `logs/20261218_145607` / `20261218_162057` / `20261218_175117` 保留历史。
- 记录：`logs/a2_rerun_driver.log`、`logs/ablation_runs.tsv`（标记 `A2_rerun_fold*`）。

**A3 结果（E3-O2a-HP，Dual + multi 融合 + bi-scan + 无 FUE + HP，2026-12-21）**：

| fold | run 目录 | best ep | MRE (mm) | SDR@2 | SDR@5 | SDR@10 | mre_L / R / N / LCA / RCA |
|---|---|---|---|---|---|---|---|
| 0 | `logs/20261221_150307` | 129 | 2.670 | 0.492 | 0.924 | 0.984 | 2.11 / 2.90 / 2.44 / 2.38 / 3.53 |
| 1 | `logs/20261221_170906` | 94 | 2.755 | 0.480 | 0.927 | 0.977 | 2.61 / 3.10 / 2.55 / 2.49 / 3.02 |
| 2 | `logs/20261221_185334` | 184 | 2.496 | 0.481 | 0.948 | 0.979 | 2.55 / 2.64 / 2.10 / 2.77 / 2.39 |
| **均值 ± std** | | | **2.640 ± 0.132** | **0.484 ± 0.007** | **0.933 ± 0.013** | **0.980 ± 0.004** | L 2.42 / R 2.88 / N 2.36 / LCA 2.54 / RCA 2.98 |

- 对照 **E3-O3-HP**（2.62 ± 0.06 / SDR@5 0.929）：A3 差 **+0.02 mm**、SDR@5 **+0.004**；
  三向 Hilbert + FUE 对 MRE 无改善（SDR@5 略高但在噪声内），最终模型的优势主要来自更小方差。
- 对照 **A2**（2.705 ± 0.122 / 0.921）：A3 均值 −0.065 mm、SDR@5 +0.012，multi-scale 融合相对 bottleneck 有利。
- 对照 **A1**（2.642 ± 0.195 / 0.920）：A3 均值持平（−0.002 mm）、SDR@5 +0.013、方差更小。
- 记录：`logs/a3_driver.log`、`logs/ablation_runs.tsv`（标记 `A3_fold*`；fold0 15:03–17:09、
  fold1 17:09–18:53、fold2 18:53–21:47）。

**核心消融总览（3 折）**：

| ID | 改动（相对 E3-O3-HP） | MRE (mm) | SDR@5 | 与 E3-O3-HP 差 |
|---|---|---|---|---|
| **E3-O3-HP** | 最终模型：Dual + multi 融合 + 三向 Hilbert + FUE + SimSiam + HP | **2.62 ± 0.06** | **0.929** | — |
| A1 E3-M-SS-HP | Merlin-only + SimSiam + HP | 2.642 ± 0.195 | 0.920 | +0.02 mm / −0.009 |
| A2 E3-SS-HP | Dual + bottleneck + SimSiam + HP | 2.705 ± 0.122 | 0.921 | +0.085 mm / −0.008 |
| A3 E3-O2a-HP | Dual + multi 融合 + bi-scan + 无 FUE + HP | 2.640 ± 0.132 | 0.933 | +0.02 mm / +0.004 |

> 结论：三项核心改动单独看增益均不大（A1/A2/A3 的 MRE 与最终模型差距 ≤0.085 mm），
> 主要区别是最终模型方差最小（±0.06）；消融结果需结合 n=3 的折间噪声谨慎解读。

### 7.9 E4 分割对比模型调研（2026-12-16；2026-12-17 更新：**只做 root**）

**原则**：后续分割只做 **root 整卷**，calc 不再跑新实验（历史结果归档）；
3D 原生、单卡 96GB 可跑、代码可得；同数据/同折/同预处理/同 root 配方，
指标 Dice / IoU / HD95。避免“模型强但配方不同”的不公平对比。

| 优先级 | 模型 | 类型 | 实现状态 | 说明 |
|---|---|---|---|---|
| P0 | **SegResNetDS** | CNN | MONAI 内置，`seg.py --arch segresnet` 已支持 | 强 CNN 基线；E0 已用于 landmark，接入成本最低 |
| P0 | **SwinUNETR** | Transformer | MONAI 内置；需在 `seg.py` 加 `--arch swinunetr`（`img_size=(224,224,160)`、`feature_size=24`、`use_checkpoint=True`） | 3D Transformer 代表；显存/训练时间需实测 |
| P0 | **SegMamba** | 3D Mamba | 本地 `SegMamba/model_segmamba/segmamba.py`（官方仓库） | 最直接的 Mamba 分割对照；输入序列为 128³ 设计，需适配 224×224×160 整卷（resample 或 patch） |
| P1 | **MedNeXt** | 现代 CNN | 外部（KFZ）；需接入 | nnU-Net Revisited 显示其多数数据集最强；强 CNN 对照 |
| P1 | **nnU-Net / ResEnc** | CNN 强基线 | 外部 nnunetv2 环境 | 主动脉根分割临床文献常用（Cvpilot 等）；流程最重但可信度最高，可作为外部 gold standard |
| P1 | **3D UX-Net** | 大核 CNN | 外部；需接入 | 3D 现代 CNN 强基线，需对比其大核设计 |
| P2 | **U-Mamba / Swin-UMamba** | 混合 CNN-Mamba | 外部；接入成本高 | Mamba 混合对照；U-Mamba 常作 3D Mamba 强基线 |
| P2 | **UNETR / BasicUNet / SegResNet plain** | Transformer/CNN | `seg.py` 已支持 | 便宜的低基线（UNETR 仅整卷 root） |

**调研结论**：
- **nnU-Net Revisited（arXiv:2404.09556, 2024）**：精心训练的 3D U-Net/nnU-Net 仍是强基线，
  多数新 Transformer/Mamba 模型未必超过；MedNeXt、ResEnc 等 CNN 在多数数据集领先，
  SwinUNETR 对配方敏感；注意目标 spacing 选择。
- **Mamba 3D 分割分析（arXiv:2503.19308, 2025）**：纯 Mamba 不总优于 CNN，混合
  CNN+Mamba（U-Mamba、SegMamba、Swin-UMamba）通常更强；SegMamba/BraTS 上
  91.32 DSC / 3.56 HD95。
- **主动脉根分割**：Cvpilot（nnU-Net 临床系统）及 3D UNet/Res-UNet/SegResNet/UNETR
  预处理对比研究；领域内尚无统一公开基准，需自建 420 例同折对比。
- 公开基准参考（非本任务数值，仅选型）：BTCV/Synapse/BraTS 上 nnU-Net、MedNeXt、
  SwinUNETR、SegMamba、U-Mamba 为常见强对照。

**建议最小对比集（P0）**：SegResNetDS + SwinUNETR + SegMamba + E3-O3-HP；
若时间允许加 **MedNeXt** 或 **nnU-Net** 作为强 CNN/临床 gold standard。
E4 已完成；后续只跑 root，先接 MONAI 内置的 SegResNetDS/SwinUNETR（改 `seg.py` 即可），
再移植 SegMamba；所有模型复用同一 `run_seg --target root` 数据/评估流程。
**A1–A3 消融已完成（2026-12-21）；Root 分割对比已完成（2026-12-23 14:01，SegResNetDS / SwinUNETR / SegMamba 各 3 折）。**

**Root 分割对比结果（2026-12-23）**：

设置：均为 scratch 随机初始化、root 整卷、同折（123/67、127/63、130/60）、同配方
（`--target root`，batch 2、300 ep、lr 2e-4、wd 1e-5、pos_weight=5、BCE+Dice）。

| 模型 | 参数量 | fold 0 Dice / IoU | fold 1 Dice / IoU | fold 2 Dice / IoU | Val Dice 均值 ± std | Val IoU 均值 | best ep | run 目录 |
|---|---|---|---|---|---|---|---|---|
| **SegResNetDS** | 87.2M | 0.9536 / 0.9120 | 0.9597 / 0.9231 | 0.9554 / 0.9156 | **0.9562 ± 0.0032** | **0.9169** | 79/199/119 | `20261221_215713` / `20261222_004246` / `20261222_061135` |
| SwinUNETR | 15.7M | 0.9523 / 0.9098 | 0.9522 / 0.9094 | 0.9509 / 0.9080 | 0.9518 ± 0.0008 | 0.9091 | 169/169/149 | `20261222_095149` / `20261222_162853` / `20261223_024736` |
| SegMamba | 67.4M | 0.9505 / 0.9069 | 0.9493 / 0.9050 | 0.9548 / 0.9142 | 0.9515 ± 0.0029 | 0.9087 | 159/74/99 | `20261223_072651` / `20261223_101522` / `20261223_115839` |
| E3-O3-HP（最终模型，O3 编码器） | 126.97M | 0.9434 / 0.8941 | 0.9509 / 0.9071 | 0.9516 / 0.9086 | 0.9486 ± 0.004 | 0.9033 | 94/214/104 | `20261216_224428` / `20261217_004903` / `20261217_044509` |
| 归档 E4 基线 | — | — | — | — | 0.948 | 0.902 ± 0.006 | — | — |

- **SegResNetDS 最好**：0.9562 ± 0.0032 / IoU 0.9169，高于 E3-O3-HP 0.0076 Dice、高于归档基线 0.0082。
- SwinUNETR 0.9518 ± 0.0008（方差最小）；SegMamba 0.9515 ± 0.0029；两者均 > E3-O3-HP。
- 注意对比口径：三个对比模型均为 scratch 随机初始化（无预训练），而 E3-O3-HP 使用 SimSiam 编码器初始化；
  即使如此，三个对比模型 root Dice 仍略高于 O3。SegMamba 内部 trilinear 128³ 推理后再插值回 224×224×160。
- 记录：`logs/seg_cmp_driver.log`、`logs/seg_cmp_runs.tsv`（`seg_cmp all done 2026-12-23 14:01:38`）；
  每 run 有 `best.pth` / `last.pth` / `log.csv` / `stdout.log`。
- 后续可选 P1/P2：MedNeXt / nnU-Net / 3D UX-Net / U-Mamba / Swin-UMamba 等。

---

## 8. 风险与待确认

### 8.1 风险

| 风险 | 对策 |
|---|---|
| O3 仅比 E3-SS 好 0.03，可能是噪声 | n=3 不显著；不据此宣称超过单分支；R1/R2 用 fold0 筛选、3 折确认 |
| 继续堆扫描/块没有收益（已发生） | O4a/O4b/O5 均负；停止该方向 |
| RCA 仍是主短板（O3 2.81） | R2 简单 ROI refiner 已负；下一步 R3 解剖图先验 |
| Z spacing 3 mm 限制局部精度 | R2 已试 1.0 mm patch refiner，仍负；暂不重做全量高分辨率 |
| 文献增益不可直接迁移 | 每个 R 先 1 折筛选，不直接上 3 折 |
| O6 SSL 过拟合 / 无效（已发生） | O6 2.74 > O3 2.64；基座保持 O3，不影响 R1–R4 |
| DINO/JEPA 算力 | 单卡不现实；R5 后置 |
| 旧结果不可比 | 同折、同 recipe、同 420 例；旧数字只作参照 |
| 预训练池缺 4 例 | 2786 例训练；记录缺失 ID，不静默改分母 |
| 标注缺失（N 只有 166/190） | existence mask 屏蔽损失和指标 |

### 8.2 待确认

1. **O6 基座决策**：O6 2.74 > O3 2.64 → **基座定为 O3**；E3-O3-R1–R5 全部基于 O3。
2. **E3-O3-R1 结果**：fold0 4.340 负；降权 25 ep 诊断 ep24 3.425 vs O3 3.346，无增益；停。
3. **E3-O3-R2 结果**：fold0 3.895 负（仅 LCA 略好）；简单 64³ heatmap refiner 泛化不足，停。
   若重试，需用 O3 out-of-fold 预测中心 + 更强正则，而不是随机 jitter。
4. **E3-O3-R3 结果**：fold0 2.788 负；仅 R 略好。纯坐标后处理无效。
   **E3-O3-R4** 3 折 **2.73 ± 0.13 / 0.907**（2.720 / 2.611 / 2.871），不如 O3 2.64；判负停止。
5. **消融范围**：核心消融只做 §7.8 的 A1/A2/A3（E3-M-SS-HP / E3-SS-HP / E3-O2a-HP）；
   FUE/tri 单独拆解、O3-MIM、O1 容量对照等扩展消融暂不安排，按需再补。

---

## 9. 环境、路径与复现

### 9.1 环境

| 环境 | 用途 | 关键包 |
|---|---|---|
| `mamba-merlin` | 主线（Mamba-1 / Bi-Mamba v3） | torch 2.9.1+cu128、monai 1.6.2、定制 `mamba_ssm 1.0.1`、`causal-conv1d 1.5.3.post1` |
| `mamba-merlin2` | O4b Mamba-2 | 官方 `mamba-ssm 2.3.2.post1`、`causal-conv1d 1.5.3.post1`（从旧环境复制） |

- GPU：单卡 RTX PRO 6000 Blackwell 96 GB（sm_120）。
- 编译 Mamba 时 `CUDA_HOME=$CONDA_PREFIX/targets/x86_64-linux`；官方 Mamba-2 还要把
  `$CONDA_PREFIX/nvvm/bin` 加进 PATH（否则 `cicc: not found`）。
- 定制 `mamba_ssm` 的 `selective_scan_interface.py` 已用 `F.conv1d` + autograd 替代
  causal-conv1d 的 4 参数调用；`mamba_ssm/__init__.py` 已把 `transformers` 依赖包在 try/except。

### 9.2 路径

- 数据：`WORK = ~/program/CTA-Foudation-model/work/prep`（420 下游 + 2786 预训练）。
- 代码：`~/program/Merlin-mamba-Foudation-model`。
- GitHub：`https://github.com/52HZMercury/Merlin-mamba-Foudation-model`（private）。
- Merlin release：`Merlin/merlin/models/checkpoints/`（符号链接，1.1 GB）。
- 归档日志：E0/E2/E3-M/E3-M-SS 共 14 个日期目录，已复制到新仓库 `logs/`（独立副本）。

### 9.3 日志约定

- run 目录：`logs/<YYYYmmdd_HHMMSS>/`，含 `log.csv` / `best.pth` / `last.pth` / TensorBoard。
- 实时 stdout：仓库根目录 `out.log`；顺序/并发 driver 每折结束复制到该 run 的 `stdout.log`。
- `logs/` 不提交 git。
- 并发 run 时不要共用 `out.log`；各自写 `stdout.log`。

### 9.4 快速命令

```bash
# 预训练
bash run_ssl.sh                      # E3 双分支 SimMIM
bash run_ssl.sh --objective simsiam  # E3-SS 双分支 SimSiam

# 下游 landmark：O3（当前最优，也是当前唯一保留的优化架构）
bash run_train.sh --grid merlin --fold 0 --arch dual --adabn --fusion multi --o3 \
  --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth

# 分割（O3 编码器）
bash run_seg.sh --target root --arch dual --adabn --fusion multi --o3 \
  --merlin-ckpt logs/20261208_235341/encoder_dual.pth
bash run_seg.sh --target calc --arch dual --adabn --fusion multi --o3 \
  --merlin-ckpt logs/20261208_235341/encoder_dual.pth \
  --patch 64,64,32 --w-bce 0.1 --sw --val-interval 20
```

> 代码已回退到 O3（`11a83f6`）：`--o4`、`--o4-mamba2`、`--o5`、`--r4`、`--w-coord`、`--w-emd`
> 以及 `refine.py` / `graph_refine.py` 已不存在。

### 9.5 代码地图

```
valve_prep/                 数据处理（index / localize / crop / targets / split）
valve_train/
├── merlin_net.py           Merlin I3ResNet + 解码器；dual / scratch / multi 融合 / O3
├── hilbert_mamba.py        HilbertMamba 编码器；HilbertUNet；三向 Hilbert 扫描 + FUE
├── ssl.py                  SimMIM / SimSiam
├── train.py                landmark 热图训练
├── seg.py                  root / calc 分割
└── data.py / losses.py
run_ssl.sh / run_train.sh / run_seg.sh
Merlin/                     Merlin 官方代码与 release checkpoint
logs/                       runs（gitignored）
docs/                       归档日志
```

---

## 10. 参考

- SegMamba: [arXiv:2401.13560](https://arxiv.org/abs/2401.13560) · [code](https://github.com/ge-xing/SegMamba)
- Mamba 医学影像综述: [arXiv:2410.02362](https://arxiv.org/abs/2410.02362)
- Hilbert-Mamba / HMCA: [arXiv:2512.24013](https://arxiv.org/abs/2512.24013)
- Rad-JEPA 3D: [arXiv:2607.26196](https://arxiv.org/abs/2607.26196)
- U-Mamba: [code](https://github.com/bowang-lab/U-Mamba)
- Swin-UMamba: [code](https://github.com/JiarunLiu/Swin-UMamba)
- Mamba-UNet: [code](https://github.com/ChrisWangYB/Mamba-UNet)
- DM-SegNet: [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S009784932500175X)
- HMC-Transducer: [npj Digital Medicine](https://link.springer.com/article/10.1038/s41746-026-02361-7)
- GALR: [IEEE](https://xplorestaging.ieee.org/document/11357217)
- Jamba / Samba / Zamba / Hymba: [Jamba](https://arxiv.org/abs/2403.19887) · [Samba](https://arxiv.org/abs/2406.07522) · [Zamba](https://arxiv.org/abs/2405.16712) · [Hymba](https://arxiv.org/abs/2411.13676)
- AAMamba: [OpenReview](https://openreview.net/forum?id=F32Cp3C4j4)
- Mamba scan analysis: [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0031320325013640)
- EMD-Regularized Heatmap Regression: [MICCAI 2026 PIPPI](https://papers.miccai.org/miccai-2026-sat/PIPPI_016.html)
- BrainSignsNET: [medRxiv](https://www.medrxiv.org/content/10.1101/2025.07.31.25332457v1.full)
- landmarker: [SoftwareX](https://www.sciencedirect.com/science/article/pii/S2352711025001323)
- Two-stage mandibular landmark: [CMPB](https://www.sciencedirect.com/science/article/pii/S0169260725005292)
- Multistage global–local 3D landmark: [IEEE](https://ieeexplore.ieee.org/document/11007031)
- Attention Voting: [MICCAI 2026](https://papers.miccai.org/miccai-2026-sat/paper/ODIN_006.pdf)
- Structural Relations for Chest X-Ray Landmarks: [MDPI](https://www.mdpi.com/2079-9292/15/3/589)
- Aortic Valve GNN: [MICCAI 2026](https://papers.miccai.org/miccai-2026/paper/5465_paper.pdf)
- TAVI-PREP: [JACC](https://www.jacc.org/doi/10.1016/j.jacc.2023.09.395)
- FORSSMANN: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10507199/)
- FM-HCT DINO vs MAE: [Nature BME 2026](https://www.nature.com/articles/s41551-026-01668-w)
- SPECTRE: [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Claessens_Scaling_Self-Supervised_and_Cross-Modal_Pretraining_for_Volumetric_CT_Transformers_CVPR_2026_paper.html)
- 3DINO: [npj Digital Medicine](https://www.nature.com/articles/s41746-025-01668-w)
