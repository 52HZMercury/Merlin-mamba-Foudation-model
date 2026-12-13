# Merlin × HilbertMamba 实验日志（v1.0 · 初始化）

> **v1.0**（2026-12-04）：**实验重置**。v0.22 及以前的日志归档到
> `docs/EXPERIMENT_LOG_v0.22_archive.md`，旧结论不再作为当前实验结论。
> 新目标：**Merlin I3ResNet + HilbertMamba 双分支**在 2790 例无标注 CTA 上预训练，
> 再用同一套 420 例下游 GT 完成原定任务（5 点 landmark、主动脉根/钙化分割、E5–E7）。
> 数据、栅格、折划分、评估协议、下游任务定义全部不变；只换编码器。
>
> **同日落地**：双分支代码（`hilbert_mamba.py` / `merlin_net.py --arch dual`）与 `mamba-merlin`
> 环境已完成；1-iter 冒烟通过（§12）。

---

## 0. 一页目标

| 项 | 设定 |
|---|---|
| 预训练 | 2790 例预训练池（实际可用 2786），零标签，Merlin 栅格 224×224×160 |
| 下游微调 | 420 例 huaxi GT，3 折 123/67、127/63、130/60 |
| 外部验证 | carry 230 例 |
| 编码器 | **Merlin I3ResNet（release 权重，BN 冻结）+ HilbertMamba（随机初始化）双分支** |
| 预训练目标 | **SimMIM 主线（E3-M / E3-H / E3）**；**SimSiam 对照（E3-M-SS / E3-H-SS / E3-SS）** |
| 下游任务 | 5 点 landmark；root / calc 分割；E5–E7 不变 |
| 主问题 | 3 分支 × 2 目标的 2×3 对照；相对小型 CNN/Transformer 基线（B1–B3）与 scratch 架构对照（B4/B5） |

**旧单分支参照线（已归档，只作对照，不参与新结论）**：

| 臂 | 指标 | 数值 |
|---|---|---|
| E0 SegResNetDS scratch | val MRE / SDR@5 | 3.23 ± 1.53 mm / 0.932 |
| E2 Merlin release | val MRE / SDR@5 | 2.89 ± 0.38 mm / 0.924 |
| E3-M Merlin + SimMIM（旧 E3b，100 ep） | val MRE / SDR@5 | 2.78 ± 0.32 mm / 0.923 |
| E3-M-SS Merlin + SimSiam（旧 E3c） | val MRE / SDR@5 | 2.67 ± 0.21 mm / 0.926 |
| E4 root 整卷 | Dice / IoU | 0.948 ± 0.003 / 0.902 ± 0.006 |
| E4 calc 滑窗 | Dice | 0.687 ± 0.039 |

新臂必须用同一套折、同一套 recipe、同一套 420 例重跑后才可比；旧数字不能直接当新结论。
E3-M 用归档 E3b（长 SimMIM 100 ep），E3-M-SS 用归档 E3c（SimSiam 100 ep）；
E3-H-SS 下游已完成；新臂结果见 §12.8–12.11，优化方案见 §13。

**新基线 B1/B2/B3（2026-12-05/07 完成，scratch、同一 landmark recipe、未调参）**：
- B1 BasicUNet3D：**3.59 ± 1.38 mm / SDR@5 0.913**
- B2 SegResNet3D：**4.07 ± 3.00 mm / SDR@5 0.922**（fold 0 异常 7.53）
- B3 UNETR3D：**9.03 ± 3.49 mm / SDR@5 0.813**（小 Transformer 未调参，明显更差）
- B4 Merlin scratch（架构对照）：**3.40 ± 0.38 mm / SDR@5 0.894**
- B5 Dual scratch（架构对照）：**3.22 ± 0.62 mm / SDR@5 0.888**

B1 低于 E0（3.23），符合"小模型下界"预期；B2 均值被 fold 0 拉高；B3 需要调参后才适合当强基线。
B4（Merlin 架构 + 随机权重）比 E2（Merlin release）差约 0.51 mm，但逐折并非全面落后（fold 1 反超），
说明预训练权重主要带来均值改善。B5 均值比 B4 低 0.18 mm，但方差更大、SDR@5 略低、fold 2 早峰；
**双分支 scratch 没有稳定优势。**

**E3 下游（2026-12-08 完成）**：dual + SimMIM，3 折 **3.02 ± 0.17 mm / SDR@5 0.913**；
比 E2（2.89）、E3-M（2.78）、E3-M-SS（2.67）都差，**双分支 + SimMIM 没有带来增益**。

**E3-SS 下游（2026-12-10 完成）**：dual + SimSiam，3 折 **2.67 ± 0.18 mm / SDR@5 0.914**；
与 E3-M-SS（2.67 ± 0.21 / 0.926）基本持平，**未超过单分支，双分支 + SimSiam 也没有增益**。
SimMIM 版本 3.02 更差 → **目标（SimSiam vs SimMIM）的影响远大于分支**。

**E3-H 下游（2026-12-10 完成）**：Hilbert-only + SimMIM，3 折 **4.83 ± 0.19 mm / SDR@5 0.642**；
远差于 Merlin/dual（2.67–3.02），**Hilbert 分支单独不足以支撑 landmark**。

**E3-H-SS 下游（2026-12-10 完成）**：Hilbert-only + SimSiam，3 折 **4.94 ± 0.11 mm / SDR@5 0.647**；
与 E3-H 持平 → **SimSiam 也救不回 Hilbert-only，问题在分支容量/局部细节**；双分支/ Merlin 仍是必需。

**O1 下游（2026-12-11 完成）**：dual + Hilbert **48/96/192/384** + SimSiam，3 折
**3.03 ± 0.21 mm / SDR@5 0.904**；比 E3-SS（2.67 ± 0.18 / 0.914）**差 0.36 mm**，
**仅恢复参数量没有增益** → 直接进入 O2 多尺度融合。

**O2a 下游（2026-12-12 完成）**：dual（16/32/64/128）+ **多尺度 gated 融合** + E3-SS 编码器，
3 折 **2.78 ± 0.06 mm / SDR@5 0.918**；比 E3-SS（2.67 ± 0.18）**差 0.11 mm**，逐折均略差，
**融合在当前 dims 上没有增益**，但方差从 ±0.18 降到 ±0.06。

**O2b 下游（2026-12-12 完成）**：dual（48/96/192/384）+ 多尺度融合 + O1 编码器，
3 折 **2.82 ± 0.11 mm / SDR@5 0.914**；比 O1（3.03 ± 0.21）**好 0.21 mm，3 折全部改善**，
但未达到 ≤2.80 目标，也仍落后单分支 E3-M-SS / E3-SS 的 **2.67**。
→ **多尺度融合能救大 Hilbert 分支，但不足以超过 Merlin 单分支；下一步 O3（完整 SegMamba 风格分支）。**

**O3 下游（2026-12-12 完成）**：双分支 + 三向 Hilbert 扫描 + FUE，基于 O2a，3 折
**2.64 ± 0.12 mm / SDR@5 0.924**（2.741 / 2.673 / 2.508）。比 O2a（2.78 ± 0.06）
**好 0.14 mm，三折全部改善**（−0.078 / −0.132 / −0.199）；比 E3-SS（2.67 ± 0.18）好 0.03 mm，
但 fold 2 略差（+0.044），三折有胜有负，**差异在噪声内**。当前 3 折均值最低，但优势不显著。

**O4a fold 0（2026-12-12）**：O3 + 16³ attention，**3.765 mm / SDR@5 0.898**（ep44 最佳，早停 94，1.3 h）。
比 O3 fold0（2.741）**差 1.02 mm**，RCA 从 3.41 恶化到 8.49；**16³ attention 明显有害，停止 O4a 补折**。

**O4b fold 0（2026-12-13）**：O3 + Mamba-2（无 attention），**2.837 mm / SDR@5 0.905**
（ep69 最佳，早停 119，1.7 h）。比 O3 fold0 **差 0.096 mm**，也仅与 O2a fold0（2.819）持平；
**Mamba-2 在当前 16/32/64/128 宽度下没有增益，停止 O4b 补折。O3 仍是当前最优。**

**O5 fold 0（2026-12-13）**：O3 + 六向 Hilbert + 可学习扫描权重，**2.846 mm / SDR@5 0.908**
（ep69 最佳，早停 119，2.1 h）。比 O3 fold0 **差 0.105 mm**，与 O4b 持平；
学到的 8 层 `scan_logits` 全部接近均匀（0.164–0.169），没有偏向任何朝向 →
**多出的三个序只是稀释了三向均值，六向 Hilbert 无增益，停止 O5 补折。**

---

## 1. 数据（不变）

### 1.1 图像

| 项 | huaxi (190) | carry (230) |
|---|---|---|
| 方向 | LPS × 420（全部） | 同 |
| 平面 spacing | 0.309 – 0.885 mm（中位 0.509） | 0.289 – 0.977（中位 0.428） |
| 层厚 | 0.30 – 0.70 mm（中位 0.625） | **0.166 – 1.50**（中位 0.5） |
| 层数 | 214 – 1112（中位 256） | 128 – 1568（中位 292） |

### 1.2 标注覆盖（`gt/` 实际文件数）

| 文件 | huaxi /190 | carry /230 |
|---|---|---|
| `L.mrk.json` | 188 | 224 |
| `R.mrk.json` | 174 | 216 |
| `N.mrk.json` | 166 | 188 |
| `LCA.mrk.json` | 190 | 226 |
| `RCA.mrk.json` | 188 | 225 |
| `annulus.mrk.json` | 188 | 217 |
| `root.nrrd` | 177 | **160** |
| `calcification.nrrd` | 177 | 226 |

缺标注很普遍（N 只有 166/190），**每个任务都必须带 per-case existence mask**；损失里按 mask 屏蔽，指标也按 mask 统计。

### 1.3 预训练池

- `pretrain/huaxi/fct_pid_*` 2219 例：`image.nii.gz` + `raw_fct_marker/`
- `pretrain/huaxi/dicom_pid_*` 571 例：只有 `image.nii.gz`
- 与下游 420 例 **患者 ID 零重叠**
- 可用裁剪图 **2786 例**（4 例心脏分割失败），位于 `WORK/merlin/<case>/image_crop.nii.gz`

预训练只用图像，不用任何标注；1444 例转换标注仍只供可选的 E10 数据消融，不属于本次主线。

### 1.4 栅格与裁剪（不变）

| 参数 | 值 |
|---|---|
| 目标 spacing | 1.5 × 1.5 × 3.0 mm |
| 输出尺寸 | 224 × 224 × 160 |
| 裁剪中心 | TotalSegmentator `total` whole-heart 质心 + 群体偏移 +16 mm 右 +16 mm 上 |
| 插值 / 越界 | 图像 linear，mask nearest；常数填充 −1000 HU |
| HU 归一化 | 固定 [−1000, 1000] → [0, 1] |

数据现状：420 下游 + 2786 预训练裁剪图已建好，可直接训练；不需要重建。

---

## 2. 模型：Merlin × HilbertMamba 双分支

### 2.1 总览

```
CT (B, 1, 224, 224, 160)
│
├─ Merlin 分支：I3ResNet（release 权重，BN 冻结，return_skips）
│    skips: 3@224×224×160, 64@112×112×160, 256@56×56×80,
│           512@28×28×40, 1024@14×14×20, 2048@7×7×10
│
└─ HilbertMamba 分支（移植 CT_Seg MambaEncoder）：
     整卷 trilinear 到 128³
     stem stride 2 → 64³
     4 stage：64³ / 32³ / 16³ / 8³（dims 16/32/64/128，depths 2/2/2/2）
     每 stage：GSC + 2×MambaLayer（Hilbert 展平 → Bi-Mamba v3 → 逆展平）
     stage3 → 8³ × 128
│
└─ 融合：1×1 conv(128→256) 零初始化，加到 Merlin bottleneck 上
         （起点严格等价于 Merlin-only）
│
└─ 解码器：同 E2 的 5 级 deconv + skip sum + ResBlock（宽度 256/128/64/32/16）
     → 5ch landmark / 1ch root / 1ch calc
```

### 2.2 Merlin 分支（不变）

- `I3ResNet(ResNet-152 inflated)`，加载 release checkpoint 的 `encode_image.i3_resnet.*`，strict。
- BN affine 冻结，running stats 默认用 Merlin 的（eval）；下游仍可用 `--adabn` 在 CTA 上重估。
- 输入轴序与翻转逻辑沿用 `valve_train/merlin_net.py`：下游 LPS → 内部翻 X/Y 成 RAS。
- 编码器约 121.7 M；`layer4` 输出 2048@7×7×10。

### 2.3 HilbertMamba 分支（新）

代码直接移植 `CT_Seg/models/hilbert3d_mamba.py` 的 `MambaEncoder`：

- **输入**：整卷 224×224×160 → trilinear 到 **128³**。参考实现要求立方体且边长是 2 的幂；
  128³ 下正好是 64³ / 32³ / 16³ / 8³ 四级，和原论文的 `num_slices_list` 对齐。
- **映射**：`Hilbert3DMapper` 预计算 side 64/32/16/8；每个 `MambaLayer` 把 `P` / `P_inv`
  缓存在 device 上，Hilbert 顺序只用于序列化，不改张量形状。
- **编码器**：`dims=(16,32,64,128)`、`depths=(2,2,2,2)`；每级先 GSC，再 2 个 MambaLayer；
  每级末尾 `InstanceNorm + MlpChannel`（通道翻倍）。
- **Mamba**：Bi-Mamba v3（`bimamba_type="v3"`、`nslices=[64,32,16,8]`，前向 + 反向 + 切片扫描），
  来自 `SegMamba/mamba` 的定制 `mamba_ssm`，配套 `causal-conv1d`。
- **输出**：stage3 = **8³ × 128**（8³ 对应整卷 16× 下采样；`MlpChannel` 输出仍是 `dims[-1]`，不是 2×）；trilinear 到 7×7×10 后与 Merlin `layer4` 融合。
- 参数量 **1.9 M**（实测，dims 16/32/64/128），远小于 Merlin 分支；显存主要花在 64³ 的
  Hilbert 序列（262k token）上。

### 2.4 融合与任务头

- `h = Conv3d(128, 256, 1)(hilbert_feat)`，**权重和 bias 零初始化** → 训练起点与 Merlin-only 完全一致，
  避免随机分支在早期把解码器带偏。
- `y = MerlinUNet.proj(merlin_layer4) + h`；解码器其余部分不变。
- Landmark 头仍为 5 通道热图（L/R/N/LCA/RCA），权重零初始化 + bias −4。
- 分割头仍为 1 通道，root / calc 分开训练。

### 2.5 预训练特征

**SimMIM（主线）**：重建走 `MerlinUNet.forward` 的解码器；Hilbert 特征经 `hilbert_proj`
零初始化融合进 bottleneck。第一步 `hilbert_proj` 只拿到自己的梯度，更新后 Hilbert 分支开始
收到梯度（零初始化融合的预期行为）。重建头 1 通道，只在被遮块上算 L1。

**SimSiam（E3 对照）**：用双分支的全局特征，保证两条分支都拿到梯度：

```
f_m = merlin_layer4.mean(dim=(2,3,4))        # 2048
f_h = hilbert_feat.mean(dim=(2,3,4))         # 128
f   = cat([f_m, f_h])                        # 2176
proj: 2176 → 512 → 512 → 512（BN + ReLU）
pred: 512 → 128 → 512（BN + ReLU）
loss = 对称负余弦 + stop-grad
```

不使用融合后的 256 维瓶颈做 SSL，避免 Hilbert 分支的梯度被 1×1 融合层稀释。

---

## 3. 预训练（E3）

一次性，与折无关；产出给所有下游臂共用。**SimMIM 主线 + SimSiam 对照，3 分支 × 2 目标**。

### 3.1 SimMIM（E3-M / E3-H / E3 主线）

```yaml
data: 2786 例预训练裁剪图（split ∈ {pretrain, pretrain_ssl}）
input: 224×224×160，固定 [−1000,1000] → [0,1]
mask: 16×16×16 block，ratio 0.75（旧 E3b 配方）
objective: 3D 掩码重建，只在被遮体素上算 L1
batch: 4；bf16；grad clip 12
optimizer: AdamW
  Merlin encoder      lr 1e-5
  Hilbert + fusion    lr 2e-4
  decoder / head      lr 2e-4
  weight_decay 1e-5
schedule: warmup 100 iter + cosine
budget: 100 iter/epoch × 100 epoch = 10,000 iter
output: logs/<TS>/encoder_dual.pth
  keys: merlin.* / hilbert.* / fuse.*
```

| ID | 分支 | 说明 |
|---|---|---|
| E3-M | Merlin only | **SimMIM**；直接采用归档 E3b（100 ep，2.78 ± 0.32；SSL `logs/20261125_120053`） |
| E3-H | HilbertMamba only | **SimMIM**；验证 Hilbert 分支单独有多少信息（代码就绪：`--arch hilbert`，1-iter smoke 通过） |
| **E3** | **Merlin + HilbertMamba** | **SimMIM 主臂** |

### 3.2 SimSiam（E3 对照）

同 100 ep × 100 iter；双视图、对称负余弦 + stop-grad；三分支都跑。

```yaml
objective: SimSiam
views: rotate ±0.15、translate ±5 vox、scale ±10%，禁翻转
optimizer: Merlin 1e-5；Hilbert+fusion 2e-4；SSL heads 2e-4
output: encoder_dual.pth（SimSiam 不训练 fuse，fuse 仍为零初始化）
```

| ID | 分支 | 说明 |
|---|---|---|
| E3-M-SS | Merlin only | **SimSiam**；直接采用归档 E3c（100 ep，2.67 ± 0.21；SSL `logs/20261125_184020`） |
| E3-H-SS | HilbertMamba only | **SimSiam**；与 E3-H 共用 `--arch hilbert`（代码就绪，smoke 通过） |
| **E3-SS** | **Merlin + HilbertMamba** | **双分支 SimSiam 对照** |

**主比较（2×3）**：

| 分支 \ 目标 | SimMIM | SimSiam |
|---|---|---|
| Merlin | E3-M（归档 E3b） | E3-M-SS（归档 E3c） |
| HilbertMamba | E3-H | E3-H-SS |
| 双分支 | E3 | E3-SS |

- 目标主效应：同分支下 SimMIM vs SimSiam。
- 分支主效应：同目标下双分支 vs 单分支。
- 交互：双分支的增益是否依赖预训练目标。

### 3.3 下游基线（从零，不预训练）

这些基线只在 420 例下游 GT 上训练，不碰预训练池；用来回答"双分支 + 预训练到底赢在哪"。

| ID | 模型 | 参数量 | 用途 | 状态 |
|---|---|---|---|---|
| B1 | BasicUNet3D（features 16/32/64/128/256/16） | 5.7 M | 小型 CNN 基线 | ✅ 完成：3.59 ± 1.38 mm / SDR@5 0.913 |
| B2 | SegResNet3D（init_filters=16，blocks 1/2/2/4） | 4.7 M | 经典残差 CNN 基线 | ✅ 完成：4.07 ± 3.00 mm / SDR@5 0.922 |
| B3 | UNETR3D（feature 16 / hidden 256 / heads 4） | 10.9 M | 小型 Transformer 基线 | ✅ 完成：9.03 ± 3.49 mm / SDR@5 0.813（未调参） |
| B4 | Merlin scratch（I3ResNet 随机初始化） | 124.9 M | 架构对照：Merlin 权重 vs 架构 | ✅ 完成：3.40 ± 0.38 mm / SDR@5 0.894 |
| B5 | Dual scratch（Merlin + Hilbert 随机初始化） | 126.8 M | 架构对照：双分支 vs 预训练 | ✅ 完成：3.22 ± 0.62 mm / SDR@5 0.888 |

- B1–B3 是"小模型也能到这个水平吗"的下界；B4/B5 分离"架构"与"预训练权重"的贡献。
- 全部用 landmark 的同一折、同一 recipe、同一 420 例；不参与 E3 的 2×3 主判定。
- `unetr` 固定整卷 `img_size=(224,224,160)`，只跑整卷任务（calc patch 不用它）。

---

## 4. 下游任务（不变）

### 4.1 5 点 landmark

- 数据：420 例 huaxi GT，3 折；每折 val 只含人工标注。
- 目标：L / R / N / LCA / RCA 五点热图，逐点 MSE + SoftDice（并集前景掩蔽）+ AdaptiveWing。
- 初始化：E3 的 `encoder_dual.pth`；对照 E0 scratch、E2 Merlin、E3-M / E3-M-SS、E3-H / E3-H-SS、E3-SS。
- 指标：val MRE（mm）、SDR@5 / SDR@10、>10 mm 病例数；按点、按 existence mask 统计。
- 同一病例必须同一折；外部 carry 230 例单独报，不参与早停。

### 4.2 主动脉根 / 钙化分割

- 数据：同 420 例裁剪图；`root_crop.nii.gz`（337 例）、`calcification_crop.nii.gz`（403 例）。
- root：整卷训练/推理，BCE(pos_weight=5) + Dice。
- calc：前景中心 patch 64×64×32（`--fg-prob 0.8`），BCE(pos_weight=50, `--w-bce 0.1`) + Dice；
  滑窗推理（`--sw`，stride=patch/2）。
- 初始化：E3；对照可复用归档 E4 配方。
- 指标：硬 Dice / IoU（th=0.5）、HD95、连通域检出率；carry 外部集 root 160 / calc 226。

### 4.3 E5–E7（不变）

| ID | 内容 | 指标 |
|---|---|---|
| **E5** | 瓣环平面自动定位：CNN 输出平面方向与中心点；以瓣环平面建立统一方向/中心参照 | 平面夹角 **4°**，中心距离约 **2 mm** |
| **E6** | 窦最低点与左冠开口定位：二叶瓣/三叶瓣；CNN 基线 → RL 逐步修正 | 平均距离 **+1 mm 左右** |
| **E7** | 钙化三维坐标 + LBBB 预测：两条技术路线比较；钙化空间分布与 LBBB 关联、关键区域贡献 | 最好 **F1 = 0.85** |

---

## 5. 实验矩阵

| ID | 编码器 / 初始化 | 预训练 | 下游 | 折 | 状态 |
|---|---|---|---|---|---|
| E0 | SegResNetDS scratch | — | landmark | 3 | 归档，作分母（`logs/20261123_151329` 等） |
| E2 | Merlin release | — | landmark | 3 | 归档，作单分支对照（`logs/20261120_235633` 等） |
| B1 | BasicUNet3D scratch | — | landmark | 3 | ✅ 完成：3.59 ± 1.38 mm / SDR@5 0.913（5.7M） |
| B2 | SegResNet3D scratch | — | landmark | 3 | ✅ 完成：4.07 ± 3.00 mm / SDR@5 0.922（4.7M） |
| B3 | UNETR3D scratch | — | landmark | 3 | ✅ 完成：9.03 ± 3.49 mm / SDR@5 0.813（10.9M，未调参） |
| B4 | Merlin scratch | — | landmark | 3 | ✅ 完成：3.40 ± 0.38 mm / SDR@5 0.894（124.9M） |
| B5 | Dual scratch | — | landmark | 3 | ✅ 完成：3.22 ± 0.62 mm / SDR@5 0.888（126.8M） |
| E3-M | Merlin + SimMIM | 2786 | landmark | 3 | 归档（旧 E3b，2.78 ± 0.32），作 SSL 对照 |
| E3-M-SS | Merlin + SimSiam | 2786 | landmark | 3 | 归档（旧 E3c，2.67 ± 0.21），作 SSL 对照 |
| E3-H | HilbertMamba + SimMIM | 2786 | landmark | 3 | ✅ 完成：**4.83 ± 0.19 mm / SDR@5 0.642**（Hilbert-only） |
| E3-H-SS | HilbertMamba + SimSiam | 2786 | landmark | 3 | ✅ 完成：**4.94 ± 0.11 mm / SDR@5 0.647**（Hilbert-only） |
| **E3** | **Merlin + HilbertMamba + SimMIM** | **2786** | landmark | 3 | ✅ 完成：**3.02 ± 0.17 mm / SDR@5 0.913**（3.7 h） |
| **E3-SS** | **Merlin + HilbertMamba + SimSiam** | **2786** | landmark | 3 | ✅ 完成：**2.67 ± 0.18 mm / SDR@5 0.914**（7.9 h） |
| O1 | Dual + Hilbert **48/96/192/384** + SimSiam | 2786 | landmark | 3 | ✅ 完成：**3.03 ± 0.21 mm / SDR@5 0.904** |
| O2a | E3-SS 编码器 + multi 融合（当前 dims 16/32/64/128） | 复用 | landmark | 3 | ✅ 完成：**2.78 ± 0.06 mm / SDR@5 0.918** |
| O2b | O1 编码器 + multi 融合（48/96/192/384） | 复用 | landmark | 3 | ✅ 完成：**2.82 ± 0.11 mm / SDR@5 0.914** |
| O3 | O2a + 三向 Hilbert 扫描 + FUE | 复用 | landmark | 3 | ✅ 完成：**2.64 ± 0.12 mm / SDR@5 0.924** |
| E4 | E3 encoder | — | root / calc 分割 | 3 × 2 | 待跑 |
| E5–E7 | — | — | plane / points / LBBB | — | 不变，后续推进 |

**判定**：2×3 因子对照（分支 × 目标）。主对比 E3（SimMIM）vs E3-M（SimMIM）vs E3-H（SimMIM）；
目标对比 E3 vs E3-SS；逐病例配对 Wilcoxon p<0.05 才算改进。B1–B5 只作参照，不参与主判定。
分割以 root Dice ≥ 0.948、calc 滑窗 Dice ≥ 0.687 为不退化线。

---

## 6. 训练配方

### 6.1 下游微调（与旧版一致）

```yaml
optimizer: AdamW
lr: head + decoder 2e-4 | Merlin encoder 1e-5 | Hilbert + fusion 2e-4（新分支从零训）
scheduler: cosine, warmup 10 epoch
weight_decay: 1e-5
amp: bf16
batch: 4（224×224×160）
epochs: 300，early stop patience 50（按 val MRE / val Dice）
loss: MSE + Dice + Wing，逐点乘 existence mask
aug: rotate ±0.15 rad, translate ±5 voxel, scale ±10%, gauss σ=0.05, p=0.3；禁止 flip
bn: Merlin 编码器全程 eval()（--adabn 除外）
norm: 固定 [−1000, 1000] → [0, 1]
```

### 6.2 参数分组

- Merlin 分支：`lr=1e-5`，BN affine 冻结（`requires_grad=False`）。
- HilbertMamba + fusion：`lr=2e-4`，从头训练。
- 解码器 / 任务头：`lr=2e-4`。
- 预训练和下游都按这三组分别设 lr；不要把所有参数塞进一个 AdamW 组。

---

## 7. 评估（不变）

- 3 折 mean ± std；carry 230 例外部集，bootstrap 95% CI。
- 与对照做**逐例配对 Wilcoxon**，p<0.05 才算改进。
- Landmark：MRE、SDR@5/10 mm，按点、按 mask 统计；分轴报告 xy / z。
- 分割：Dice、IoU、HD95、连通域检出率；root 整卷、calc 滑窗。
- 推理：3 折 ensemble，峰值用亚体素质心。
- **主指标 SDR@5 mm**：3 mm 层厚下 SDR@2 明显偏低，是栅格限制，不是模型差异。

---

## 8. 算力与路径

- 机器：单卡 RTX PRO 6000 Blackwell 96 GB（sm_120）。
- **新环境 `mamba-merlin`**（2026-12-04 建）：从 `ctafdm` 克隆，torch 2.9.1+cu128；
  另装 `cuda-nvcc 12.8.93`，并从 `SegMamba/mamba` 源码编译了定制 `mamba_ssm`（Bi-Mamba v3）
  和 `causal-conv1d 1.5.3.post1`（均含 sm_120）。`run_*.sh` 默认用这个 Python。
- 数据路径不变：`WORK = ~/program/CTA-Foudation-model/work/prep`（420 下游 + 2786 预训练已建）。
- 新代码仓库：`~/program/Merlin-mamba-Foudation-model`（本次 SFTP 初始化）。
- GitHub：`https://github.com/52HZMercury/Merlin-mamba-Foudation-model`（private；本地 `origin`，
  旧远程已改名 `old-origin`）。
- Merlin release checkpoint：复用旧仓库的 `Merlin/merlin/models/checkpoints/`（1.1 GB，符号链接）。
- 旧 E3b SimMIM 权重：`logs/20261125_120053/encoder.pth`（E3-M 复用）。
- 旧 E3c SimSiam 权重：`logs/20261125_184020/encoder.pth`（E3-M-SS 复用）。
- 归档日志（E0 / E2 / E3-M / E3-M-SS 共 14 个日期目录）已复制到
  `~/program/Merlin-mamba-Foudation-model/logs/`（独立副本，22 GB）。

| 阶段 | 预估 | 说明 |
|---|---|---|
| E3 SimMIM 预训练 | ✅ 实测 **3.2 h**（1.15 s/iter） | 100 ep × 100 iter；loss 0.1479→0.0116；`encoder_dual.pth` 474 MB |
| E3 下游 3 折 | ✅ 实测 **3.7 h** | 2.822 / 3.110 / 3.114 mm；`logs/20261208_174703` 等 |
| E3-SS SimSiam 对照 | ✅ 实测 **3.5 h**（1.27 s/iter） | loss −0.1614→−0.9771；`encoder_dual.pth` 474 MB |
| E3-SS 下游 3 折 | ✅ 实测 **7.9 h** | 2.807 / 2.746 / 2.464 mm；平均 2.67 |
| O1 下游 3 折 | ✅ 实测 **6.8 h** | 3.130 / 3.159 / 2.789 mm；平均 3.03 |
| O2a + O2b 下游 3 折（并发） | ✅ 实测 **11.1 h / 10.9 h wall** | 6 个 run 共享 GPU；约 88 / 107 s/epoch |
| O3 下游 3 折 | ✅ 实测 **6.9 h** | 2.50 / 2.15 / 2.30 h；482 epoch，约 52 s/epoch |
| E3-H SimMIM 消融 | ✅ 实测 **0.8 h**（0.28 s/iter） | loss 0.0120；`encoder_hilbert.pth` 7.2 MB |
| E3-H 下游 3 折 | ✅ 实测 **1.7 h** | 4.773 / 5.044 / 4.672 mm；平均 4.83 |
| E3-H-SS SimSiam 消融 | ✅ 实测 **0.9 h**（0.32 s/iter） | loss −0.2037→−0.9822；`encoder_hilbert.pth` 7.2 MB |
| E3-H-SS 下游 3 折 | ✅ 实测 **1.4 h** | 4.853 / 4.897 / 5.054 mm；平均 4.94 |
| E3-M / E3-M-SS | 0 h | 归档 E3b / E3c，不重跑 |
| 下游 3 折（每臂） | 4–5 h | 与旧 E3 的 4.23 h 同量级 |
| B1 3 折 | ✅ 实测 **9.8 h** | 5.169 / 2.608 / 2.983 mm |
| B2 3 折 | ✅ **14.4 h wall**（与 B3 并行） | 3.3 / 6.3 / 4.8 h；共享 GPU 后约 88–93 s/epoch |
| B3 3 折 | ✅ **12.9 h wall**（与 B2 并行） | 6.3 / 2.5 / 4.0 h；fold 1 早停于 99 epoch |
| B4 3 折 | ✅ 实测 **6.1 h** | 3.616 / 2.965 / 3.625；约 37 s/epoch |
| B5 3 折 | ✅ 实测 **5.4 h** | 2.718 / 3.039 / 3.909；约 41 s/epoch |
| root + calc 3 折 | 8–10 h | 旧 E4 实测 6.5 + 2.6 h |
| 合计（E3 + E3-SS + E3-H/H-SS + 分割） | **~35–40 h** | 不含 E5–E7 和 B1–B5 |
| 基线 B1–B5 实际 | **9.8 + 14.5 + 6.1 + 5.4 ≈ 36 h** | 全部完成 |

---

## 9. 实施清单

已写：

```
valve_train/
├── hilbert_mamba.py   # MambaEncoder + HilbertUNet + load_hilbert_ckpt；Hilbert 双射 demo
├── merlin_net.py      # MerlinUNet(dual=True, scratch=True)：Hilbert 分支 + 融合 + forward_ssl
├── ssl.py             # --arch dual/hilbert/merlin；SimMIM（默认）/ SimSiam；encoder_dual/hilbert.pth
├── train.py           # --arch dual / hilbert / merlin / dual_scratch / merlin_scratch /
│                      #   basicunet / segresnet_plain / unetr
└── seg.py             # 同上（unetr 固定整卷，只跑整卷任务）
run_ssl.sh / run_train.sh / run_seg.sh   # 默认 arch dual + mamba-merlin
```

**环境**：`mamba-merlin` 已从 `ctafdm` 克隆；`cuda-nvcc 12.8.93`、`causal-conv1d 1.5.3.post1`
和定制 `mamba_ssm`（Bi-Mamba v3）已在服务器编译（sm_120）。编译时的关键 env：
`CUDA_HOME=$CONDA_PREFIX`，`CPLUS_INCLUDE_PATH=$CONDA_PREFIX/targets/x86_64-linux/include`
加 pip `nvidia/*/include`（排除 `cuda_runtime`），`LIBRARY_PATH` / `LD_LIBRARY_PATH` 指向
`targets/x86_64-linux/lib` 和 pip `nvidia/*/lib`。

⚠ `causal-conv1d 1.5.3` 的 C++ 签名（8 参数）与 SegMamba 定制 mamba 的 4 参数调用不兼容。
已在 site-packages 的 `selective_scan_interface.py` 里把 causal conv 换成等价的
`F.conv1d` + autograd（`_causal_conv1d_fwd` / `_causal_conv1d_bwd`）；sm_120 前向/反向已通过。
另：`mamba_ssm/__init__.py` 里的 `MambaLMHeadModel` 需要 `transformers`，已用 try/except 包住；
本任务只用 `Mamba`，不装 transformers。

**冒烟（2026-12-04 通过）**：
1. `python -m valve_train.hilbert_mamba`：CPU 双射 + CUDA fwd/bwd ok。
2. SimSiam：`ssl --arch dual --batch 4 --max-iters 1`：loss 0.0039、**2.88 s/iter**；
   `encoder_dual.pth`（merlin 934 / hilbert 256 / fuse 2 个张量）严格回载通过。
3. SimMIM：同命令默认 objective：loss 0.4525、**3.57 s/iter**；`encoder_dual.pth` 已保存。
4. 全模型 batch 4 fwd+bwd 峰值 **40.2 GB**（96 GB 卡余量充足）。

**下一步**：
1. ✅ E3 下游完成：**3.02 ± 0.17 mm / SDR@5 0.913**；fold 0/1/2 = `logs/20261208_174703` /
   `20261208_193313` / `20261208_203302`。下一步 E3-SS / E3-H / E3-H-SS。
2. ✅ E3-SS 下游完成：**2.67 ± 0.18 mm / SDR@5 0.914**；fold 0/1/2 =
   `logs/20261209_134615` / `20261209_161059` / `20261209_192047`。下一步 E3-H / E3-H-SS 或 E4。
3. ✅ E3-H 下游完成：**4.83 ± 0.19 mm / SDR@5 0.642**；fold 0/1/2 =
   `logs/20261210_144916` / `20261210_153854` / `20261210_155638`。
   ✅ E3-H-SS 下游完成：**4.94 ± 0.11 mm / SDR@5 0.647**；下一步 E4 或模型优化 O1。
4. ~~B1–B5 基线~~ ✅ 全部完成（§12.3–§12.7）：B1 3.59、B2 4.07、B3 9.03、B4 3.40、B5 3.22。
5. ✅ O1（3.03）、O2a（2.78）、O2b（2.82）、O3（**2.64**）全部完成。
   O3 三折均值最低，但仅比 E3-SS 2.67 好 0.03，优势不显著；下一步 O4（Mamba-2 / attention 混合）。

---

## 10. 风险

| 风险 | 对策 |
|---|---|
| `mamba_ssm` 在 Blackwell / sm_120 上编译或运行失败 | 环境已编译；先跑 `hilbert_mamba.py` 和 2-iter 冒烟确认 kernel 真能跑；失败再退纯 PyTorch |
| Hilbert 分支被融合层忽略（梯度太小） | 融合侧零初始化 + 独立 lr 2e-4；监控两分支特征范数；E3-H / E3-H-SS 消融 |
| SimMIM 重建头 + 零初始化融合让 Hilbert 分支起步慢 | `hilbert_proj` 只零初始化一次，第一步后即更新；监控两分支梯度范数 |
| SimSiam 对照坍缩 | 沿用旧 E3c（E3-M-SS）的 stop-grad + 对称损失；loss 长期贴近 −1 时降 lr / 加 predictor |
| 双分支显存不够（batch 4） | 先测峰值；不够则 batch 2 + 梯度累积 2，保持等效 batch 4 |
| Hilbert 64³ 序列（262k token）显存/速度超预期 | 参考 CT_Seg 用 batch 2；先 batch 1/2 实测；OOM 则减 depths 或把 stem 步长改大（从 32³ 起步） |
| 新分支破坏 Merlin 预训练特征 | Merlin BN 冻结、lr 1e-5；融合零初始化；前 100 iter 只训新分支（可选 warmup） |
| 新旧结果不可比 | 同折、同 recipe、同 420 例；旧数字只作参照线，不直接下结论 |
| 预训练池 4 例缺失 | 2786 例训练；记录缺失 ID，不静默改变分母 |

---

## 11. 待确认

1. 预训练目标：SimMIM 主线 E3-M / E3-H / E3；SimSiam 对照 E3-M-SS / E3-H-SS / E3-SS。旧 E3b / E3c 分别归档为 E3-M / E3-M-SS。
2. Hilbert 分支用 Bi-Mamba v3 还是标准 Mamba？已装 v3，默认按参考实现走。
3. 融合只在 bottleneck 还是也做多尺度 skip 融合？默认只做 bottleneck（最小改动）。
4. E0 / E2 是否重跑？默认复用归档数字作参照线；若审稿要求严格同批，再各补 3 折。
5. 服务器新目录 `~/program/Merlin-mamba-Foudation-model` 只放代码；数据继续读旧目录 `WORK`，确认可接受。
6. E3-H / E3-H-SS 的 `--arch hilbert`（HilbertUNet，Hilbert-only + 轻量解码器）已实现；
   landmark / SimMIM / SimSiam 1-iter smoke 通过，待正式跑。
7. 基线跑几折？默认 B1–B5 各 3 折；预算紧时 B1/B2 先 1 折筛选，B3/B4/B5 保留 3 折。
8. B2/B3 是否调参重跑？B2 方差大（fold 0 7.53），B3 未调参 9.03；默认保留为"未调参下界"，
   不占主线时间；需要强 Transformer 基线时再单独调 lr/warmup/patch/深监督。

---

## 12. 实验记录

> 新日志从 v1.0 起，只记录双分支实验。旧记录见 `docs/EXPERIMENT_LOG_v0.22_archive.md`。
>
> run 目录统一遵循仓库约定：`logs/<YYYYmmdd_HHMMSS>/`（`log.csv` / `best.pth` / `last.pth`），
> 根目录 `out.log`；`/logs/` 不提交 git。归档日志和每个新 run 都是独立目录（非硬链接）。
> 并发 run（如 B2 + B3）时，后者的 stdout 写到自己的 `logs/<TS>/stdout.log`，避免覆盖根 `out.log`；
> `log.csv` / 权重 / TensorBoard 仍在各自的 run 目录。

### 12.1 归档基线（2026-12-04 补录，旧单分支）

| ID | 初始化 / 目标 | 逐折 MRE (mm) | 均值 ± std | SDR@5 | 日志目录 |
|---|---|---|---|---|---|
| E0 | SegResNetDS scratch | 4.991 / 2.406 / 2.289 | 3.23 ± 1.53 | 0.932 | `20261123_151329` / `20261123_175705` / `20261123_224747` |
| E2 | Merlin release | 2.862 / 3.274 / 2.521 | 2.89 ± 0.38 | 0.924 | `20261120_235633` / `20261121_021601` / `20261121_031215` |
| E3-M | Merlin + SimMIM 100 ep | 3.026 / 2.897 / 2.421 | **2.78 ± 0.32** | 0.923 | SSL `20261125_120053`；fold `20261125_143415` / `20261125_154918` / `20261125_170423` |
| E3-M-SS（旧 E3c） | Merlin + SimSiam 100 ep | 2.665 / 2.886 / 2.462 | **2.67 ± 0.21** | 0.926 | SSL `20261125_184020`；fold `20261125_212250` / `20261125_224049` / `20261126_000251` |

> 以上是旧单分支结果，只作参照；新 E3 / E3-SS（双分支）与 E3-H / E3-H-SS（Hilbert 单分支）
> 必须同折、同 recipe、同 420 例重跑后才可比。

### 12.2 新日志记录

| 日期 | ID | 内容 | 结果 | 结论 |
|---|---|---|---|---|
| 2026-12-04 | ENV | `mamba-merlin` 环境 | `mamba_ssm 1.0.1` + `causal-conv1d 1.5.3` + conv fallback；sm_120 fwd/bwd ok | 可训练 |
| 2026-12-04 | matrix | E3 增加 Merlin / HilbertMamba + SimSiam | 2×3 分支 × 目标对照；E3-M-SS 归档 E3c | 待跑 |
| 2026-12-04 | baseline smoke | B1–B5，1 iter | 5.7 / 4.7 / 10.9 / 124.9 / 126.8 M；train/val 通过 | 通过 |
| 2026-12-04/05 | B1 | BasicUNet3D scratch，3 折 | 5.169 / 2.608 / 2.983 → **3.59 ± 1.38 mm**；SDR@5 0.913 ± 0.021；9.8 h | 完成；略低于 E0 3.23 |
| 2026-12-06/07 | B2 | SegResNet3D scratch，3 折 | 7.525 / 2.373 / 2.303 → **4.07 ± 3.00 mm**；SDR@5 0.922；14.4 h wall | 完成；fold 0 异常 |
| 2026-12-06/07 | B3 | UNETR3D scratch，3 折（与 B2 并行） | 7.564 / 13.014 / 6.518 → **9.03 ± 3.49 mm**；SDR@5 0.813；12.9 h wall | 完成；未调参，明显差 |
| 2026-12-07 | B4 | Merlin scratch（124.9M），3 折 | 3.616 / 2.965 / 3.625 → **3.40 ± 0.38 mm**；SDR@5 0.894；6.1 h | 完成；比 E2 差约 0.51 mm |
| 2026-12-07/08 | B5 | Dual scratch（Merlin + Hilbert，126.8M），3 折 | 2.718 / 3.039 / 3.909 → **3.22 ± 0.62 mm**；SDR@5 0.888；5.4 h | 完成；与 B4 持平略低、方差大 |
| 2026-12-08 | E3 SimMIM | Dual，SimMIM（mask 0.75），100 ep × 100 iter | `logs/20261208_132657/encoder_dual.pth`；loss 0.1479→0.0116；1.15 s/iter；3.2 h | 完成 |
| 2026-12-08 | E3-H prep | `--arch hilbert`：landmark / SimMIM / SimSiam 各 1 iter | 2.5M（decoder 0.6 + hilbert 1.9）；loss 0.2520 / −0.0175；`encoder_hilbert.pth` 256 张量、回载 ok | 通过 |
| 2026-12-08 | E3 下游 | dual + E3 SimMIM 编码器，landmark 3 折 | 2.822 / 3.110 / 3.114 → **3.02 ± 0.17 mm**；SDR@5 0.913；3.7 h | 完成；低于 E2 / E3-M / E3-M-SS |
| 2026-12-08/09 | E3-SS | Dual，SimSiam，100 ep × 100 iter | `logs/20261208_235341/encoder_dual.pth`；loss −0.1614→−0.9771；1.27 s/iter；3.5 h | 预训练完成 |
| 2026-12-09/10 | E3-SS 下游 | dual + E3-SS 编码器，landmark 3 折 | 2.807 / 2.746 / 2.464 → **2.67 ± 0.18 mm**；SDR@5 0.914；7.9 h | 完成；与 E3-M-SS 持平 |
| 2026-12-10 | E3-H 预训练 | Hilbert-only，SimMIM，100 ep × 100 iter | `logs/20261210_004053/encoder_hilbert.pth`；loss 0.0120；0.28 s/iter；0.8 h | 完成 |
| 2026-12-10 | E3-H 下游 | Hilbert-only + E3-H 编码器，landmark 3 折 | 4.773 / 5.044 / 4.672 → **4.83 ± 0.19 mm**；SDR@5 0.642；1.7 h | 完成；Hilbert-only 明显弱 |
| 2026-12-10 | E3-H-SS | Hilbert-only，SimSiam，100 ep × 100 iter | `logs/20261210_175500/encoder_hilbert.pth`；loss −0.2037→−0.9822；0.32 s/iter；0.9 h | 预训练完成 |
| 2026-12-10 | E3-H-SS 下游 | Hilbert-only + E3-H-SS 编码器，landmark 3 折 | 4.853 / 4.897 / 5.054 → **4.94 ± 0.11 mm**；SDR@5 0.647；1.4 h | 完成；与 E3-H 持平 |
| 2026-12-10 | O1 impl | `--hilbert-dims 48,96,192,384`；dual SimSiam 1 iter | Hilbert 15.67M / HilbertUNet 21.13M / dual 140.71M；loss −0.0158（batch 4）；ckpt 回载 ok | 代码就绪 |
| 2026-12-10/11 | O1 预训练 | dual，Hilbert 48/96/192/384，SimSiam，100 ep × 100 iter | `logs/20261210_210608/encoder_dual.pth`；loss −0.9784；1.79 s/iter；5.0 h | 完成 |
| 2026-12-11 | O1 下游 | dual + O1 编码器，landmark 3 折 | 3.130 / 3.159 / 2.789 → **3.03 ± 0.21 mm**；SDR@5 0.904；6.8 h | 完成；低于 E3-SS |
| 2026-12-11 | O2a impl | `--fusion multi`；O2a/O2b 各 1 iter | O2a 126.97M（fusion 0.175M）；O2b 140.97M（fusion 0.349M）；loss 0.9160 / 0.9170 | 代码就绪 |
| 2026-12-11/12 | O2a 下游 | dual + E3-SS 编码器 + multi 融合，landmark 3 折 | 2.819 / 2.805 / 2.707 → **2.78 ± 0.06 mm**；SDR@5 0.918；11.1 h | 完成；未超 E3-SS 2.67 |
| 2026-12-11/12 | O2b 下游 | dual + O1 编码器 + multi 融合，landmark 3 折 | 2.831 / 2.920 / 2.700 → **2.82 ± 0.11 mm**；SDR@5 0.914；10.9 h（与 O2a 并发） | 完成；比 O1 好 0.21，仍未达 2.80 |
| 2026-12-12 | O3 impl | `--o3`：三向 Hilbert 序 + FUE，基于 O2a | 126.97M（与 O2a 同）；E3-SS ckpt strict 回载 ok；1 epoch loss 0.9150，49.9 s；`logs/20261212_092825` | 代码就绪 |
| 2026-12-12 | O3 fold 0 | dual + multi + 三向 Hilbert + FUE，O3 全量 | **2.741 mm** @ep129（早停 179）；SDR@2/5/10 0.441/0.921/0.987；2.5 h；`logs/20261212_093244` | 完成；单折未达 2.70，但 3 折均值 2.64 |
| 2026-12-12 | O3 fold 1/2 | 同 fold 0 | 2.673 / 2.508 → **3 折 2.64 ± 0.12 mm**；SDR@5 0.924；总 6.9 h | 完成；三折均值最低，但仅比 E3-SS 好 0.03 |
| 2026-12-12 | O4a impl | `--o4`：O3 + 16³ 轻量 attention | 127.27M（+0.30M）；smoke loss 0.9149，50.1 s；`logs/20261212_222134` | 代码就绪 |
| 2026-12-12 | O4a fold 0 | dual + multi + O3 + 16³ attention，全量 | **3.765 mm** @ep44（早停 94）；SDR@5 0.898；1.3 h；`logs/20261212_222300` | 完成；比 O3 fold0 2.741 差 1.02，停止补折 |
| 2026-12-13 | O4b impl | `--o4-mamba2`：O3 + Mamba2（无 attention），新 env `mamba-merlin2` | 126.86M；128³ fwd/bwd ok；稳态 46.7 s/epoch；2 ep val 17.46 | 代码就绪 |
| 2026-12-13 | O4b fold 0 | 同 O4b，全量 | **2.837 mm** @ep69（早停 119）；SDR@5 0.905；1.7 h；`logs/20261213_090828` | 完成；比 O3 fold0 差 0.096，停止补折 |
| 2026-12-13 | O5 impl | `--o5`：O3 + 六向 Hilbert + 可学习扫描权重 | 126.97M（+48）；E3-SS ckpt 可加载；smoke 61.8 s/epoch；`logs/20261213_165248` | 代码就绪 |
| 2026-12-13 | O5 fold 0 | 同 O5，全量 | **2.846 mm** @ep69（早停 119）；SDR@5 0.908；2.1 h；`logs/20261213_165419` | 完成；比 O3 fold0 差 0.105，停止补折 |
| 2026-12-13 | O6 impl | `ssl.py --o3`：O3 架构 + SimSiam 继续预训练 | 1 iter loss 0.0245；ckpt 含 `fuse.0.*`；O3 下游可加载 | 代码就绪 |
| 2026-12-13 | O6 SSL | dual + O3 + SimSiam，100 ep × 100 iter | `logs/20261213_213847` 起跑（21:38） | 运行中 |
| 2026-12-04 | E3 smoke | 双分支 SimSiam，1 iter，batch 4 | loss 0.0039；2.88 s/iter；峰值 40.2 GB；`encoder_dual.pth` 回载 ok | 通过 |
| 2026-12-04 | E3 smoke | 双分支 SimMIM（mask 0.75），1 iter，batch 4 | loss 0.4525；3.57 s/iter；`encoder_dual.pth` 已保存 | 通过 |
| 2026-12-04 | downstream smoke | landmark 1 iter + root seg 1 iter，双分支初始化 | 训练/验证/ckpt 加载通过；seg 峰值 39.1 GiB | 通过 |

### 12.3 B1 明细（BasicUNet3D scratch，2026-12-05 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261204_175409` | 269 / 219 | 5.169 | 0.502 | 0.892 | 0.956 |
| 1 | `logs/20261204_210302` | 279 / 229 | 2.608 | 0.546 | 0.914 | 0.974 |
| 2 | `logs/20261205_002449` | 264 / 214 | 2.983 | 0.536 | 0.934 | 0.972 |
| **均值 ± std** | | | **3.59 ± 1.38** | **0.528 ± 0.023** | **0.913 ± 0.021** | **0.967 ± 0.010** |

逐点 MRE 均值：L 2.50 / R 4.24 / N 3.26 / LCA 4.68 / RCA 3.25 mm；
R/LCA 折间方差大（fold 0 的 R 7.52、LCA 7.33 拉高均值）。

- 配方：`ARCH=basicunet bash run_train.sh --grid merlin --fold N`，300 epoch 上限、patience 50；
  实际 269/279/264 epoch 早停，合计 **9.8 h**（3.15 / 3.36 / 3.26 h）。
- 结论：小型 CNN 下界 **3.59 mm**，比 E0 SegResNetDS（3.23）略差；单纯换小 CNN 不带来增益，
  E2/E3 的差异仍需同架构对照（B4/B5）解释。

### 12.4 B2 明细（SegResNet3D scratch，2026-12-07 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261206_144805` | 209 / 159 | 7.525 | 0.537 | 0.905 | 0.956 |
| 1 | `logs/20261206_180436` | 249 / 199 | 2.373 | 0.560 | 0.914 | 0.980 |
| 2 | `logs/20261207_002341` | 184 / 134 | 2.303 | 0.519 | 0.948 | 0.990 |
| **均值 ± std** | | | **4.07 ± 3.00** | **0.538 ± 0.020** | **0.922 ± 0.023** | **0.975 ± 0.018** |

逐点 MRE 均值：L 2.97 / R 4.90 / N 4.69 / LCA 2.77 / RCA 5.17 mm。
fold 0 的 R 9.40、N 9.79、RCA 10.65 是异常；fold 1/2 的 2.37/2.30 实际优于 B1。

- 与 B3 并行，共享 GPU；合计 **14.4 h wall**（3.3 / 6.3 / 4.8 h），epoch ~88–93 s。
- 结论：plain SegResNet 方差很大（2.3–7.5 mm），不能当稳定强基线；若要复用，建议加深监督/调 lr 后重跑。

### 12.5 B3 明细（UNETR3D scratch，2026-12-07 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261206_163113` | 259 / 209 | 7.564 | 0.483 | 0.829 | 0.895 |
| 1 | `logs/20261206_224937` | 99 / 49 | 13.014 | 0.427 | 0.758 | 0.831 |
| 2 | `logs/20261207_012006` | 164 / 114 | 6.518 | 0.522 | 0.851 | 0.896 |
| **均值 ± std** | | | **9.03 ± 3.49** | **0.477 ± 0.048** | **0.813 ± 0.048** | **0.874 ± 0.037** |

逐点 MRE 均值：L 5.23 / R 7.20 / N 13.59 / LCA 3.90 / RCA 15.67 mm；
N/RCA 是主要失败点，fold 1 最佳仅 ep49、早停于 99。

- 与 B2 并行，共享 GPU；合计 **12.9 h wall**（6.3 / 2.5 / 4.0 h）。
- 结论：当前 recipe 下 UNETR3D 欠拟合/不稳定，**9.03 mm 只作未调参下界**，不宜直接与 E3 主结论对比；
  若要把 Transformer 当强基线，需要单独调 lr/warmup/patch/深监督后重跑。

### 12.6 B4 明细（Merlin scratch，架构对照，2026-12-07 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261207_114000` | 99 / 49 | 3.616 | 0.346 | 0.848 | 0.959 |
| 1 | `logs/20261207_124306` | 284 / 234 | 2.965 | 0.467 | 0.911 | 0.974 |
| 2 | `logs/20261207_154819` | 174 / 124 | 3.625 | 0.498 | 0.924 | 0.962 |
| **均值 ± std** | | | **3.40 ± 0.38** | **0.437 ± 0.080** | **0.894 ± 0.041** | **0.965 ± 0.008** |

逐点 MRE 均值：L 2.66 ± 0.03 / R 2.97 ± 0.33 / N 2.47 ± 0.31 / LCA 3.49 ± 1.11 / RCA 5.28 ± 1.27 mm。

- 合计 **6.1 h**（1.05 / 3.09 / 1.94 h）；约 37 s/epoch。fold 0 最佳仅 ep49、早停于 99，说明 scratch 优化早峰。
- 与 E2（Merlin release，2.89 ± 0.38 / SDR@5 0.924）对比：B4 均值差 **+0.51 mm**、SDR@5 −0.030；
  但 fold 1 反超（2.965 vs 3.274），fold 0/2 E2 更好。**预训练权重主要带来均值改善，不是每折稳定占优。**
- B4 3.40 mm 与 B1 3.59 / E0 3.23 同量级：Merlin 架构本身不弱，但 release 权重仍有约 0.5 mm 的均值收益。

### 12.7 B5 明细（Dual scratch，架构对照，2026-12-08 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261207_205625` | 194 / 144 | 2.718 | 0.495 | 0.905 | 0.971 |
| 1 | `logs/20261207_231224` | 174 / 124 | 3.039 | 0.467 | 0.917 | 0.970 |
| 2 | `logs/20261208_011845` | 74 / 24 | 3.909 | 0.284 | 0.841 | 0.934 |
| **均值 ± std** | | | **3.22 ± 0.62** | **0.415 ± 0.115** | **0.888 ± 0.041** | **0.959 ± 0.021** |

逐点 MRE 均值：L 2.70 ± 0.56 / R 3.34 ± 0.62 / N 2.56 ± 0.11 / LCA 2.86 ± 0.95 / RCA 4.58 ± 0.95 mm。

- 合计 **5.4 h**（2.27 / 2.11 / 1.00 h），约 41 s/epoch；fold 0 的 2.718 是所有基线里最好的单折。
- fold 2 最佳仅 ep24、早停于 74，波动明显；B5 std 0.62 明显大于 B4 的 0.38。
- B4 vs B5：B5 均值低 0.18 mm，但 SDR@5 低 0.006、方差更大——**双分支 scratch 没有稳定优势**；
  E2（2.89 ± 0.38 / 0.924）仍优于两者。双分支的增益要靠 E3 预训练来检验。

### 12.8 E3 下游明细（dual + SimMIM，2026-12-08 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261208_174703` | 139 / 89 | 2.822 | 0.448 | 0.905 | 0.984 |
| 1 | `logs/20261208_193313` | 74 / 24 | 3.110 | 0.424 | 0.911 | 0.980 |
| 2 | `logs/20261208_203302` | 69 / 19 | 3.114 | 0.401 | 0.924 | 0.976 |
| **均值 ± std** | | | **3.02 ± 0.17** | **0.424 ± 0.023** | **0.913 ± 0.010** | **0.980 ± 0.004** |

逐点 MRE 均值：L 2.61 ± 0.41 / R 2.84 ± 0.18 / N 2.36 ± 0.10 / LCA 2.80 ± 0.31 / RCA 4.39 ± 0.28 mm。

- 合计 **3.7 h**（1h46 / 1h00 / 0h55），约 42 s/epoch；fold 1/2 最佳仅 ep24/19，早峰明显。
- E3 3.02 mm 低于 E2（2.89）、E3-M（2.78）、E3-M-SS（2.67）：**双分支 + SimMIM 没有带来增益**。
- 对 B5 scratch（3.22）：预训练只降 0.20 mm；单分支 B4→E3-M 的预训练收益是 0.62 mm。
  说明当前双分支 SimMIM 的迁移效率明显更差；需要 E3-SS 判断是"目标"还是"分支"的问题。

### 12.9 E3-SS 下游明细（dual + SimSiam，2026-12-09/10 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261209_134615` | 134 / 84 | 2.807 | 0.486 | 0.892 | 0.978 |
| 1 | `logs/20261209_161059` | 204 / 154 | 2.746 | 0.513 | 0.904 | 0.967 |
| 2 | `logs/20261209_192047` | 174 / 124 | 2.464 | 0.516 | 0.945 | 0.979 |
| **均值 ± std** | | | **2.67 ± 0.18** | **0.505 ± 0.017** | **0.914 ± 0.028** | **0.975 ± 0.007** |

逐点 MRE 均值：L 2.53 ± 0.13 / R 2.81 ± 0.33 / N 2.37 ± 0.40 / LCA 2.55 ± 0.10 / RCA 3.09 ± 0.65 mm。

- 合计 **7.9 h**（2.41 / 3.16 / 2.32 h），约 42 s/epoch；fold 1 跑到 204 epoch，最佳 ep154。
- 对比 E3（dual SimMIM）3.02 ± 0.17 / 0.913：**SimSiam 好 0.34 mm，目标比分支更关键**。
- 对比 E3-M-SS（旧 E3c 单分支 SimSiam）2.67 ± 0.21 / 0.926：均值完全相同、SDR@5 低 0.012，
  **双分支 + SimSiam 没有带来增益**。
- 对 B5 scratch（3.22）：预训练降 0.55 mm；单分支 B4→E3c 是 0.73 mm。双分支迁移仍略弱，但差距缩小。
- 结论：SimSiam 是更合适的目标；双分支在 landmark 上没有证明价值；下一步看 E3-H / E3-H-SS。

### 12.10 E3-H 下游明细（Hilbert-only + SimMIM，2026-12-10 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261210_144916` | 244 / 194 | 4.773 | 0.140 | 0.629 | 0.943 |
| 1 | `logs/20261210_153854` | 84 / 34 | 5.044 | 0.099 | 0.593 | 0.914 |
| 2 | `logs/20261210_155638` | 149 / 99 | 4.672 | 0.159 | 0.706 | 0.913 |
| **均值 ± std** | | | **4.83 ± 0.19** | **0.133 ± 0.031** | **0.642 ± 0.058** | **0.923 ± 0.017** |

逐点 MRE 均值：L 3.83 ± 0.47 / R 4.90 ± 0.09 / N 3.91 ± 0.36 / LCA 5.16 ± 0.36 / RCA 6.25 ± 0.06 mm。

- 合计 **1.7 h**（0.83 / 0.30 / 0.53 h），约 12 s/epoch；fold 1 最佳仅 ep34、早停 84。
- Hilbert-only 4.83 mm 远差于 E3-M-SS / E3-SS（2.67）和 E3（3.02）；RCA 6.25 是主要短板。
- 结论：**Hilbert 分支单独不足以支撑 landmark**，局部细节仍需 Merlin CNN；E3-H 只作分支下界。
- E3-H-SS（SimSiam）见 §12.11；然后 E4 分割。

### 12.11 E3-H-SS 下游明细（Hilbert-only + SimSiam，2026-12-10 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261210_185655` | 144 / 94 | 4.853 | 0.133 | 0.663 | 0.930 |
| 1 | `logs/20261210_192614` | 169 / 119 | 4.897 | 0.132 | 0.656 | 0.924 |
| 2 | `logs/20261210_200135` | 99 / 49 | 5.054 | 0.128 | 0.623 | 0.917 |
| **均值 ± std** | | | **4.94 ± 0.11** | **0.131 ± 0.003** | **0.647 ± 0.022** | **0.924 ± 0.007** |

逐点 MRE 均值：L 3.90 ± 0.29 / R 4.65 ± 0.24 / N 4.04 ± 0.23 / LCA 5.08 ± 0.26 / RCA 6.87 ± 0.45 mm。

- 合计 **1.4 h**（0.49 / 0.59 / 0.36 h），约 12 s/epoch；fold 2 最佳仅 ep49。
- E3-H（SimMIM）4.83 ± 0.19 / 0.642 vs E3-H-SS 4.94 ± 0.11 / 0.647：**同一水平，SimSiam 没有救回 Hilbert-only**。
- 结论：Hilbert-only 约 4.9 mm，与 SSL 目标无关；局部细节缺失是分支本身的问题。
  这支持 §13 的 O1/O2 方向——先恢复容量，再做多尺度融合；单纯换目标无效。

### 12.12 O1 下游明细（dual + Hilbert 48/96/192/384 + SimSiam，2026-12-11 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261211_105754` | 189 / 139 | 3.130 | 0.419 | 0.892 | 0.965 |
| 1 | `logs/20261211_133823` | 154 / 104 | 3.159 | 0.447 | 0.894 | 0.964 |
| 2 | `logs/20261211_155223` | 124 / 74 | 2.789 | 0.509 | 0.927 | 0.965 |
| **均值 ± std** | | | **3.03 ± 0.21** | **0.458 ± 0.046** | **0.904 ± 0.020** | **0.965 ± 0.001** |

逐点 MRE 均值：L 2.44 ± 0.26 / R 3.22 ± 0.55 / N 2.47 ± 0.35 / LCA 2.80 ± 0.18 / RCA 4.16 ± 0.52 mm。

- 合计 **6.8 h**（2.68 / 2.23 / 1.86 h），约 50 s/epoch。
- O1 3.03 ± 0.21 / 0.904 vs E3-SS **2.67 ± 0.18 / 0.914**：**差 0.36 mm，参数恢复没有增益**。
- O1 与 E3 SimMIM（3.02）几乎相同；SimSiam 的增益在更大 Hilbert 分支上消失。
- 结论：**参数不是瓶颈**；融合只在 bottleneck 的问题更突出 → 直接做 O2 多尺度融合。

### 12.13 O2a 下游明细（dual + E3-SS 编码器 + 多尺度融合，2026-12-12 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261211_201036` | 154 / 104 | 2.819 | 0.441 | 0.902 | 0.978 |
| 1 | `logs/20261211_235114` | 199 / 149 | 2.805 | 0.460 | 0.907 | 0.974 |
| 2 | `logs/20261212_044849` | 104 / 54 | 2.707 | 0.505 | 0.945 | 0.972 |
| **均值 ± std** | | | **2.78 ± 0.06** | **0.469 ± 0.033** | **0.918 ± 0.023** | **0.975 ± 0.003** |

逐点 MRE 均值：L 2.50 ± 0.25 / R 2.90 ± 0.17 / N 2.48 ± 0.37 / LCA 2.61 ± 0.12 / RCA 3.37 ± 0.46 mm。

- 合计 **11.1 h**（3.68 / 4.96 / 2.49 h），457 epoch，约 88 s/epoch（与 O2b 共享 GPU）。
- vs E3-SS（2.807 / 2.746 / 2.464）逐折 **+0.012 / +0.059 / +0.243 mm**，三折都略差；
  mean +0.11 mm，**多尺度融合在当前 dims 上没有增益**。SDR@5 0.918 vs 0.914 基本持平。
- 方差从 E3-SS 的 ±0.18 降到 ±0.06；fold 2 仍在 ep54 早峰，说明小分支 + 融合的过拟合模式没变。

### 12.14 O2b 下游明细（dual + O1 编码器 + 多尺度融合，2026-12-12 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261211_201337` | 164 / 114 | 2.831 | 0.444 | 0.905 | 0.975 |
| 1 | `logs/20261212_005756` | 119 / 69 | 2.920 | 0.474 | 0.894 | 0.964 |
| 2 | `logs/20261212_043056` | 84 / 34 | 2.700 | 0.429 | 0.945 | 0.979 |
| **均值 ± std** | | | **2.82 ± 0.11** | **0.449 ± 0.023** | **0.914 ± 0.027** | **0.973 ± 0.008** |

逐点 MRE 均值：L 2.55 ± 0.15 / R 2.65 ± 0.22 / N 2.48 ± 0.33 / LCA 2.73 ± 0.49 / RCA 3.63 ± 0.64 mm。

- 合计 **10.9 h**（4.74 / 3.55 / 2.59 h），367 epoch，约 107 s/epoch（与 O2a 共享 GPU）。
- vs O1（3.130 / 3.159 / 2.789）逐折 **−0.299 / −0.239 / −0.089 mm**，**三折全部改善**，
  mean −0.21 mm；SDR@5 0.904 → 0.914。融合确实救回了一部分大分支的性能。
- 但 2.82 仍未达到 ≤2.80 的目标，也仍落后 E3-M-SS / E3-SS 的 **2.67**；
  O2b（大分支 + 融合）2.82 还不如 O2a（小分支 + 融合）2.78，**继续加宽 + 融合不是答案**。
- 结论：融合方式有效但增益有限；下一步应改 **Hilbert 分支结构**（O3：三向 Hilbert 扫描 + GSC + FUE + 768 维 decoder），
  而不是继续 O1 的宽度或 O2 的 gated 1×1。

### 12.15 O3 下游明细（O2a + 三向 Hilbert 扫描 + FUE，2026-12-12 完成）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261212_093244` | 179 / 129 | 2.741 | 0.441 | 0.921 | 0.987 |
| 1 | `logs/20261212_135923` | 149 / 99 | 2.673 | 0.467 | 0.907 | 0.980 |
| 2 | `logs/20261212_160825` | 154 / 104 | 2.508 | 0.471 | 0.945 | 0.983 |
| **均值 ± std** | | | **2.64 ± 0.12** | **0.460 ± 0.016** | **0.924 ± 0.019** | **0.983 ± 0.004** |

逐点 MRE 均值：L 2.46 ± 0.25 / R 2.84 ± 0.32 / N 2.48 ± 0.32 / LCA 2.61 ± 0.14 / RCA 2.81 ± 0.54 mm。

- 合计 **6.9 h**（2.50 / 2.15 / 2.30 h），482 epoch，约 52 s/epoch。
- vs O2a（2.819 / 2.805 / 2.707）逐折 **−0.078 / −0.132 / −0.199 mm**，**三折全部改善**，
  mean **−0.14 mm**；SDR@5 0.918 → 0.924。同编码器、同融合，只改 Hilbert 分支，结论干净：
  **三向 Hilbert + FUE 有效**。
- vs E3-SS（2.807 / 2.746 / 2.464）逐折 **−0.066 / −0.073 / +0.044 mm**，mean **−0.03 mm**；
  fold 2 反而略差，三折有胜有负，n=3 下**不能声称显著优于 E3-SS**。
- 当前 3 折均值 **2.64** 为所有臂最低，SDR@5 0.924 与 E3-M-SS 的 0.926 基本持平；
  优势幅度小于折间方差，建议下一步转 O4，而不是继续微调 O3。

### 12.16 O5 fold 0 明细（O3 + 六向 Hilbert + 可学习扫描权重，2026-12-13）

| 折 | run 目录 | 早停 / 最佳 epoch | MRE (mm) | SDR@2 | SDR@5 | SDR@10 |
|---|---|---|---|---|---|---|
| 0 | `logs/20261213_165419` | 119 / 69 | 2.846 | 0.400 | 0.908 | 0.975 |

逐点 MRE：L 2.13 / R 3.11 / N 2.48 / LCA 2.48 / RCA 4.02 mm。

- 单折 **2.1 h**（16:54→18:58），119 epoch，约 63 s/epoch。
- vs O3 fold0（2.741）**+0.105 mm**；vs O4b fold0（2.837）基本持平。
- 学到的 8 层 `scan_logits` softmax 权重全部在 **0.164–0.169**（均匀为 0.1667），
  没有偏向任何 Hilbert 朝向；可学习权重没有起到选择作用，六个序等价于把三向均值再平滑一次。
- 结论：**六向 Hilbert 无增益，O5 fold0 已足够判负，停止 fold 1/2**；O3 的三向仍是当前最好。

---

## 13. E3 模型优化方案（2026-12-10 起草）

> 目标：在不改变数据、折划分和评估协议的前提下，把 E3 从当前"dual 2.67 / SimMIM 3.02"往上推。
> 先做低风险的参数量恢复，再做多尺度融合与 Mamba 混合架构；本方案只列计划，代码/实验随后按优先级推进。
>
> **约束**：所有 Mamba 扫描必须沿 **Hilbert 序列**（核心创新点），不引入 Z-order/Morton 等替代曲线；
> 本轮只优化 **E3 整体（dual）模型**，Hilbert-only、SimMIM 对照、扫描消融等最优架构确定后再做。

### 13.1 现状判断

- E3-SS（dual + SimSiam）**2.67 ± 0.18**，与 E3-M-SS（Merlin 单分支 + SimSiam，归档 E3c）**2.67 ± 0.21** 持平；
  E3（dual + SimMIM）**3.02 ± 0.17** 更差；E3-H（Hilbert-only + SimMIM）**4.83 ± 0.19**、
  E3-H-SS（Hilbert-only + SimSiam）**4.94 ± 0.11** 都明显弱，**Hilbert-only ~4.9 与目标无关**。
- 结论：**当前双分支没有超过单分支**；问题不只在预训练目标，Hilbert 分支的**容量、局部细节和融合方式**都有嫌疑。
- 当前 Hilbert 分支：`dims=(16,32,64,128)`、`depths=(2,2,2,2)`，编码器 **1.85 M**；
  CT_Seg 为省参数把它从 SegMamba 默认的 `[48,96,192,384]` 降了约 **8.5×**。
- 当前融合只发生在 **bottleneck（8³×128）**；Hilbert 的 64³ / 32³ / 16³ 多尺度特征全部丢弃。
  E3-H / E3-H-SS 的 4.83 / 4.94 mm 说明 Hilbert 分支单独缺少局部细节，**多尺度融合可能比单纯加参数更关键**。
- **O2 验证（2026-12-12）**：多尺度融合让 O2b 比 O1 好 0.21（3.03 → 2.82），方向正确；
  但 O2a 2.78 仍不如 E3-SS 2.67，O2b 也不如 O2a → **融合不是决定性因素，Hilbert 分支结构才是下一步**。
- **O3 验证（2026-12-12）**：三向 Hilbert + FUE 相对 O2a 三折全部改善（2.78 → **2.64**，−0.14），
  说明改分支结构有效；但相对 E3-SS 2.67 仅好 0.03、fold 2 略差 → **尚不能确认超过单分支**。
- **O4 验证（2026-12-13）**：16³ attention 3.765、Mamba-2 2.837，均差于 O3 fold0 2.741 →
  **当前宽度下加 attention 或换 Mamba-2 都没有增益，O3 仍是最优；O4 路线停止。**
- **O5 验证（2026-12-13）**：六向 Hilbert + 可学习权重 2.846，也差于 O3 fold0 2.741；
  8 层权重全接近均匀 → **朝向数量不是瓶颈，三向已足够；O5 路线停止。**

### 13.2 第一步：恢复 SegMamba 参数量（O1）

SegMamba 官方默认（[ge-xing/SegMamba](https://github.com/ge-xing/SegMamba)，arXiv:2401.13560）：
`feat_size=[48,96,192,384]`、`depths=[2,2,2,2]`、`hidden_size=768`。
CT_Seg 的 HilbertMamba 在配置里改成了 `feat_size=[16,32,64,128]`；本项目沿用了这个缩小版。

| 配置 | dims | Hilbert 编码器 | 我们的 HilbertUNet | dual 总参数 |
|---|---|---|---|---|
| 当前 | 16 / 32 / 64 / 128 | 1.85 M | ~2.5 M | 126.8 M |
| **恢复（O1）** | **48 / 96 / 192 / 384** | **15.67 M** | **21.13 M** | **140.71 M** |
| 更大（O1+，可选） | 96 / 192 / 384 / 768 | 61.67 M | ~78 M（估算） | ~187 M（估算） |

- 参数量来自实际实例化（编码器含 Mamba/GSC/MLP；O1 的 HilbertUNet 解码器实测 5.5 M）。
- O1 只改宽度，不改扫描方式、深度和预训练数据；dual 增量约 **+13.9 M**，显存/时间预计增加 20–40%。
- 若 O1 仍不涨，再考虑 96/192/384/768 或完整 SegMamba 的 768 维 decoder（O3）。

**代码改动**（先改代码再跑）：

1. `HilbertBranch` 已支持 `dims`；`HilbertUNet` 解码器目前硬编码 128/64/32/16，
   改为按 `dims[-1] / dims[-2] / dims[-3] / dims[0]` 生成 up/skip/block。
2. `MerlinUNet` 的 Hilbert 分支改为可配置 `hilbert_dims`；`hilbert_proj` 输入维度 = `dims[-1]`（384）。
3. `ssl.py`：
   - dual 的 `feat_dim = 2048 + dims[-1]`（O1 = 2432）；
   - hilbert-only 的 `feat_dim = dims[-1]`（O1 = 384）；
   - `encoder_dual.pth` / `encoder_hilbert.pth` 键格式不变。
4. `ssl.py` / `train.py` / `seg.py` 增加 `--hilbert-dims 48,96,192,384`（默认当前 16/32/64/128，保持旧实验可复现）。
5. `Hilbert3DMapper` 的 side 仍是 64/32/16/8，不变。
6. ✅ **已实现（2026-12-10）**：
   - 参数：Hilbert **15.67 M**、HilbertUNet **21.13 M**（解码器 5.5 M）、dual **140.71 M**。
   - 冒烟：dual SimSiam batch 2 loss **−0.0214**（2.35 s/iter）；batch 4 loss **−0.0158**
     （3.45 s/iter 首 iter）；`encoder_dual.pth` 1192 张量回载 ok；
     landmark dual 2.4 s / hilbert 1.6 s，各 1 iter 通过。
   - 全量 O1 预训练完成（2026-12-11 02:05）：loss **−0.9784**，1.79 s/iter，**5.0 h**；
     `encoder_dual.pth` 527 MB。
   - 下游 3 折完成（2026-12-11 17:44）：**3.03 ± 0.21 mm / SDR@5 0.904**，6.8 h；
     低于 E3-SS（2.67 / 0.914）→ **仅恢复参数量没有增益，转 O2 多尺度融合**。

**O1 实验臂（本轮只跑整体模型）**：

| ID | 模型 | 预训练 | 下游 | 目的 |
|---|---|---|---|---|
| **E3-O1-SS** | **dual，Hilbert 48/96/192/384** | **SimSiam** | 3 折 | **参数恢复主实验** |

判定：O1 相对 E3-SS（2.67）的逐病例配对 Wilcoxon p<0.05，或均值 ≤2.55；否则参数不是瓶颈。

**暂缓的消融（等最优架构确定后再做）**：E3-O1-MIM（SimMIM 目标对照）、
E3-O1-HSS（Hilbert-only，容量 vs 融合对照），以及所有 Hilbert-only / 扫描消融。
本轮只优化 **E3 整体（dual）模型**，不同时铺开消融实验。

### 13.3 Mamba 混合架构调研（截至 2026-12）

| 方向 / 方法 | 核心 | 对本项目的启示 | 文献 |
|---|---|---|---|
| **SegMamba**（MICCAI 2024） | TSMamba：GSC + 三向（前向/反向/层间）Mamba；FUE 过滤 skip 不确定性；3D 原生 128³ | 我们的 Hilbert 分支只保留了 GSC + Bi-Mamba；可补 FUE、**在 Hilbert 序列上做三向扫描**，并恢复 768 维 decoder；不替换 Hilbert 曲线 | [arXiv:2401.13560](https://arxiv.org/abs/2401.13560) · [code](https://github.com/ge-xing/SegMamba) |
| **U-Mamba**（2024） | CNN 编码器 + Mamba bottleneck 的 U 形混合 | 与 E3 dual 同构；说明 CNN 主干 + Mamba 全局块是稳妥组合 | [code](https://github.com/bowang-lab/U-Mamba) |
| **Swin-UMamba**（MICCAI 2024） | ImageNet 预训练 Swin + Mamba，强调初始化 | 预训练/初始化是最大杠杆之一；Hilbert 分支目前从零开始 | [code](https://github.com/JiarunLiu/Swin-UMamba) |
| **Mamba-UNet**（2024） | 纯 Mamba U-Net | 3D 上通常弱于混合模型；与 E3-H 4.83 的现象一致 | [code](https://github.com/ChrisWangYB/Mamba-UNet) |
| **DM-SegNet**（Computers & Graphics 2025） | 多尺度融合 Mamba decoder + 四向空间 Mamba | 直接针对"encoder-decoder 不兼容"；对应我们的多尺度融合缺口 | [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S009784932500175X) |
| **HMC-Transducer**（npj Digital Medicine 2026） | 分层 Mamba-CNN + 每级 gated fusion | 每级门控融合 Mamba 全局与 CNN 局部，适合替代当前单点 bottleneck 融合 | [npj Digital Medicine](https://link.springer.com/article/10.1038/s41746-026-02361-7) |
| **GALR**（2025） | 多尺度 dual-attention Mamba + CNN decoder refinement | 边界细化；对 landmark 的局部精度可能有帮助 | [IEEE](https://xplorestaging.ieee.org/document/11357217) |
| **Hilbert-Mamba / HMCA**（arXiv:2512.24013） | Hilbert 展平 + Mamba + 跨注意力融合 | 验证 Hilbert 扫描路线；HMCA 可借鉴为分支间融合 | [arXiv:2512.24013](https://arxiv.org/abs/2512.24013) |
| **Jamba / Samba / Zamba / Hymba**（2024–2025） | SSM 与 Transformer 按 1:5–1:8 交错 + MoE/SWA | 若做"大模型"预训练，采用 hybrid 比例而非纯 Mamba；3D 上可加少量 attention block | [Jamba](https://arxiv.org/abs/2403.19887) · [Samba](https://arxiv.org/abs/2406.07522) · [Zamba](https://arxiv.org/abs/2405.16712) · [Hymba](https://arxiv.org/abs/2411.13676) |
| **Rad-JEPA 3D**（arXiv:2607.26196） | H-Mamba（Mamba-2 + GQA）+ JEPA 自监督，12 万 CT | 医学 3D 基础模型的方向：混合扫描 + 潜空间预测，而非仅重建/对比 | [arXiv:2607.26196](https://arxiv.org/abs/2607.26196) |

> §13.3 的文献链接已并入上表；R1–R5 的文献见 §13.7 与文末「参考」。

**调研共识**：

1. **混合 CNN-Mamba 优于纯 Mamba**：CNN 保局部纹理，Mamba 补长程；纯 Mamba 在细节任务上偏弱。
2. **多尺度融合是当前最大结构缺口**：我们只在 bottleneck 融合，DM-SegNet / HMC-Transducer / GALR 都强调逐级融合。
3. **初始化/预训练很关键**：Swin-UMamba 的 ImageNet 初始化带来稳定增益；Merlin 有权重，Hilbert 没有。
4. **扫描方式仍可挖，但只限 Hilbert**：Hilbert 序列上的单向/三向/多向扫描、多尺度 Hilbert、序列位置编码；
   **不引入 Z-order/Morton 等替代曲线**——Hilbert 扫描是核心创新点。
5. **大模型层面**：Jamba/Samba 的 SSM:Attention ≈ 6:1、Mamba-2、MoE；直接照搬到 2786 例小数据不现实，但可借"少量 attention + Mamba"的混合块。

### 13.4 候选优化路线（按优先级）

> 本轮只做 **E3 整体（dual）模型** 的优化；Hilbert-only、SimMIM 对照、扫描消融等
> 等最优架构确定后再做。

| 优先级 | ID | 改动 | 预期 | 成本 |
|---|---|---|---|---|
| P0 | **E3-O1** | Hilbert dims 16/32/64/128 → 48/96/192/384（dual + SimSiam） | 排除"容量不足" | 低（改配置 + 解码器） |
| P1 | **E3-O2a** ✅ | 当前 dims 16/32/64/128 + 多尺度 gated 融合：Hilbert 64/32/16/8 四级特征注入 Merlin 对应 skip | 隔离"融合"效应（同 E3-SS 编码器）；结果 **2.78 ± 0.06** | 中 |
| P1 | **E3-O2b** ✅ | O1 dims 48/96/192/384 + 多尺度 gated 融合 | 检验融合能否救大分支（同 O1 编码器）；结果 **2.82 ± 0.11** | 中 |
| P2 | **E3-O3** ✅ | **基于 O2a**，只改 Hilbert 分支内部：**Hilbert 三向扫描** + FUE（GSC 调整） | 隔离"分支结构"效应；结果 **2.64 ± 0.12** | 中高 |
| P2 | **E3-O4a** ✅ | **在 O3 上**加 16³ 轻量 attention（6 个 Mamba 层后 1 个，约 6:1） | 结果 **3.765**（fold0，比 O3 差 1.02）→ 负 | 低 |
| P2 | **E3-O4b** ✅ | 用 **Mamba-2** 替换 Bi-Mamba v3（新 env `mamba-merlin2`） | 结果 **2.837**（fold0，比 O3 差 0.10）→ 负 | 高 |
| P3 | **E3-O5** ✅ | **Hilbert 扫描改进（仅 Hilbert）**：六向 Hilbert + 可学习扫描权重 | 结果 **2.846**（fold0，比 O3 差 0.105）→ 负 | 低 |
| P3 | **E3-O6** ▶ | **O3 架构 + SimSiam 继续预训练**（目标/初始化路线） | 提升迁移；SSL 运行中 | 中 |
| P0 | **E3-O3(O6)-R1** | 基座 + soft-argmax 坐标 L1 + distance-weighted EMD 正则 | 对齐 MRE；文献 1.77 vs SSE 2.30 | 低（1 折 2.5 h） |
| P1 | **E3-O3(O6)-R2** | 基座粗点 → 每点 ROI patch（64³/96³，1.0–1.5 mm）→ 小 refiner | 主动脉瓣文献主流；重点救 RCA/LCA | 中高（3–5 h） |
| P1 | **E3-O3(O6)-R3** | 基座 5 点 + 距离/角度 → GNN/MLP refiner | 修正解剖离群点，尤其 RCA | 低（<1 h） |
| P2 | **E3-O3(O6)-R4** | ROI-guided Hilbert token 选择（AAMamba 路线） | 用 ROI/token 选择替代“更多扫描方向” | 高 |
| P3 | **E3-O3(O6)-R5** | DINO-style multi-crop / JEPA（O6 无效时） | 文献支持 DINO > MAE，但算力高 | 很高 |

> 编号中的 **O3(O6)** 表示基座二选一：O6 3 折若优于 O3，则用 O6；否则用 O3。
> 方法细节、文献依据和判定线见 §13.7。

**O2 与 O1 的关系**：代码复用 O1 的 `--hilbert-dims` / 自适应解码器，但实验**不要求**建立在 O1 权重上。
O2a 用当前 dims + E3-SS 编码器（只改融合，隔离融合效应）；O2b 用 O1 dims + O1 编码器
（只改融合，检验融合能否救大分支）。先 O2a。

**O2a 实现状态（2026-12-11）**：`GatedFusion` 已接入 `MerlinUNet(fusion="multi")`，
Hilbert 的 8³/16³/32³/64³ 特征分别注入解码器 7×7×10 / 14×14×20 / 28×28×40 / 56×56×80；
`proj_h` 与 gate 零初始化，起点等价 Merlin-only。`--fusion multi` 已接入 train/seg（默认 bottleneck）。
参数：O2a **126.97 M**（融合 0.175 M）、O2b **140.97 M**（融合 0.349 M）。
1-iter smoke：O2a loss 0.9160（2.4 s）、O2b loss 0.9170（2.6 s），均通过。
全量 O2a 3 折完成：**2.78 ± 0.06 mm / SDR@5 0.918**（2026-12-12 07:18，11.1 h）。
O2b 3 折完成：**2.82 ± 0.11 mm / SDR@5 0.914**（2026-12-12 07:06，10.9 h）；
两 run 并发，合计约 78 GB。均复用原编码器，**未做新的 SSL 预训练**。

**是否重新预训练**：O2a / O2b 第一轮**不重新 SSL**。E3-SS / O1 编码器已经预训练；
multi-scale fusion 是新的**解码器侧**模块，先在 420 下游 GT 上训练，保持同编码器、同折、同 recipe，
只变融合——这是为了干净隔离"融合"本身。注意 SimSiam 当前 SSL 特征不经过 fusion，不能直接预训练融合；
要预训练融合应走 SimMIM（重建走解码器），本轮不做。

**建议顺序**：O1（✅）→ O2a（✅）→ O2b（✅）→ O3（✅ 2.64）→ O4a/O4b/O5（✅ 均负）→
O6（▶ SSL）→ 选出更优基座 → **E3-O3(O6)-R1 → R2 → R3 → R4**（见 §13.7）。
O2 的结果说明融合本身不够：O2b 虽比 O1 好 0.21，但仍不如 O2a，也不如单分支 2.67。

**O3 的基线（2026-12-12 定）**：以 **O2a** 为底——dual、Hilbert dims **16/32/64/128**、
multi-scale gated 融合、E3-SS 编码器全部保留；**只替换 Hilbert 分支内部**
（Bi-Mamba v3 双向 → 三向 Hilbert 扫描，补 FUE / 调整 GSC），Merlin 编码器与解码器不动。
不切到 48/96/192/384（O2b 已证明加宽 + 融合 2.82 不如 O2a 2.78）。
SegMamba 的 768 维 decoder 属于 Hilbert-only 分支，不在 dual 的 O3 范围内；若后续做 E3-H 再单独评估。
所有消融（E3-O1-MIM、E3-O1-HSS、融合预训练）**等最优架构确定后再做**。

**O3 实现状态（2026-12-12）**：`--o3` 已接入 train/seg，要求 `--arch dual --fusion multi`。
三向 Hilbert 序 = 基础序 + 坐标循环旋转 (x,y,z)→(y,z,x)/(z,x,y)，三个序**共享同一 Bi-Mamba v3**
（参数不变），输出取均值；FUE 按 SegMamba 公式 `z·(2−u), u=−p log p, p=σ(mean_c z)`
作用于四级 Hilbert skip。O3 实测 **126.97 M（与 O2a 完全一致）**，E3-SS `encoder_dual.pth`
可 **strict 回载**；全模型 1 epoch smoke：loss 0.9150、49.9 s/epoch（O2a 42.2 s），
`logs/20261212_092825`。**3 折完成：2.64 ± 0.12 mm / SDR@5 0.924**（2.741 / 2.673 / 2.508；
`logs/20261212_093244` / `20261212_135923` / `20261212_160825`；总 6.9 h）。
相对 O2a（2.78）三折全部改善，mean −0.14；相对 E3-SS（2.67）mean −0.03，fold 2 略差，优势不显著。
实时 stdout 写仓库根目录 `out.log`，每折结束复制到 run 目录 `stdout.log`。

**O4a 实现状态（2026-12-12）**：`--o4` = O3 + `HilbertAttention`，在 stage2（16³，4096 token）
之后插 1 个 4-head full attention + MLP；`out_proj` 与 MLP 末层零初始化，训练起点严格等于 O3。
参数 **127.27 M（+0.30 M）**；E3-SS ckpt 部分加载（仅 `encoder.token_attn.*` 13 个参数随机初始化）。
smoke：loss 0.9149、50.1 s/epoch（O3 49.9 s），`logs/20261212_222134`。
fold 0 完成：**3.765 mm / SDR@5 0.898**（ep44，早停 94，1.3 h，`logs/20261212_222300`），
比 O3 fold0 2.741 **差 1.02 mm**，RCA 3.41 → 8.49。**16³ attention 有害，O4a 停止补折。**
**O4b（Mamba-2）**：`--o4-mamba2` = **O3 + Mamba2，不加 attention**（O4a 已证明 attention 有害）。
Mamba2 替换 `stages` 内的 Bi-Mamba v3，每个 Hilbert 序正/反各跑一次；只加载
downsample/GSC/MLP/norm，stages 随机初始化。新 env `mamba-merlin2` 已编译成功
（`mamba-ssm 2.3.2` + 复制 `causal-conv1d 1.5.3.post1`，`MAMBA2_OK`）。
smoke：**126.86 M**，128³ fwd/bwd 通过；full epoch 首轮 147.7 s（kernel 编译），
**稳态 46.7 s/epoch**（O3 49.9 s）。
**fold 0 完成：2.837 mm / SDR@5 0.905**（ep69，早停 119，1.7 h，`logs/20261213_090828`），
比 O3 fold0 2.741 **差 0.096**，仅与 O2a fold0 2.819 持平 → **Mamba-2 在当前宽度下无增益，停止补折**。

**O5 实现状态（2026-12-13）**：`--o5` = O3 + **六向 Hilbert 扫描** + **可学习扫描权重**。
六个序 = 3 个循环旋转 (x,y,z)/(y,z,x)/(z,x,y) + 3 个轴交换 (x,z,y)/(y,x,z)/(z,y,x)；
每层 `scan_logits`（6 个参数，softmax 加权），初始等权，训练起点等于三向均值。
参数 **126.97 M（仅 +48）**；E3-SS ckpt 可加载，仅 `scan_logits` 随机初始化。
smoke：loss 0.9150、**61.8 s/epoch**（O3 49.9 s，+24%），`logs/20261213_165248`。
**fold 0 完成：2.846 mm / SDR@5 0.908**（ep69，早停 119，2.1 h，`logs/20261213_165419`），
比 O3 fold0 2.741 **差 0.105**；8 层 scan 权重均接近均匀（0.164–0.169），没有选择任何朝向。
**六向只是稀释三向均值，O5 判负，停止补折。**

**O6 实现状态（2026-12-13）**：`--o6` 暂记为 **O3 架构 + SimSiam 继续预训练**（目标/初始化路线）。
`ssl.py` 新增 `--o3`：dual 用 O3 三向 Hilbert + FUE + multi 融合；从 E3-SS `encoder_dual.pth`
继续 100 ep × 100 iter（同 E3-SS 预算），下游仍用 O3 架构加载该 encoder。
smoke：1 iter loss 0.0245，4.72 s/iter（首 iter 开销）；`fuse.0.*` 已写入 checkpoint；
O3 下游模型可 strict 加载该 encoder。SSL 已起跑（`logs/20261213_213847`），
driver 随后自动跑 fold 0/1/2（`logs/o6_driver.log`）。预计 SSL 4–5 h + 下游 7 h。
不要一次全上；每步只改一个因素，保持同折、同 recipe、同 420 例。

### 13.5 预算与成功标准

- O1（dual + SimSiam）：✅ 预训练 **5.0 h** + 下游 **6.8 h**；结果 **3.03 ± 0.21 / 0.904**，
  未达到 ≤2.55 的目标 → **参数不是瓶颈，直接转 O2**。
- O2a（当前 dims + E3-SS 编码器）：✅ **11.1 h**；结果 **2.78 ± 0.06 / 0.918**。
  目标 ≤2.55 **未达成**（差 0.23）；三折均略差于 E3-SS，仅方差更小。
- O2b（O1 dims + O1 编码器）：✅ **10.9 h**（与 O2a 并发）；结果 **2.82 ± 0.11 / 0.914**。
  目标 ≤2.80 **未达成**（差 0.02），但三折均优于 O1（−0.21）。
- **O2 小结**：多尺度融合对大 Hilbert 分支有稳定增益，但不足以超过 Merlin 单分支 2.67；
  继续加宽/加融合收益递减 → 转 **O3 改 Hilbert 分支结构**。
- O3（三向 Hilbert + FUE，基于 O2a）：✅ **2.64 ± 0.12 / 0.924**（2.741 / 2.673 / 2.508；6.9 h）。
  比 O2a 2.78 三折全部改善（−0.14）；比 E3-SS 2.67 好 0.03，但 fold 2 略差，**优势不显著**。
  O3 的成功标准（相对 O2a fold0 ≤2.70）单折未达，但 3 折均值改善明确。
- **O4a**（O3 + 16³ attention）：fold 0 ✅ **3.765 / 0.898**（1.3 h，`logs/20261212_222300`），
  比 O3 fold0 2.741 差 1.02，RCA 8.49；**负结果，停止补折**。
- **O4b**（O3 + Mamba2，无 attention）：fold 0 ✅ **2.837 / 0.905**（1.7 h，`logs/20261213_090828`），
  比 O3 fold0 2.741 差 0.096，Mamba-2 在当前 16/32/64/128 宽度下无增益；**负结果，停止补折**。
- **O4 小结**：attention（O4a 3.765）和 Mamba-2（O4b 2.837）都不如 O3（fold0 2.741）；
  O3 仍是当前最优架构，O4 路线暂止。
- **O5**（O3 + 六向 Hilbert + 可学习权重）：fold 0 ✅ **2.846 / 0.908**（2.1 h，`logs/20261213_165419`），
  比 O3 fold0 2.741 差 0.105；scan 权重全均匀，六向无增益；**负结果，停止补折**。
- **O5 小结**：三向（O3）优于六向（O5）；继续增加 Hilbert 朝向没有收益，O5 路线停止。
- **O6**（O3 + SimSiam 继续预训练）：▶ SSL 运行中（`logs/20261213_213847`，21:38 起跑），
  100 ep × 100 iter，预计 4–5 h；随后自动跑下游 3 折（约 7 h），总约 11–12 h。
- **E3-O3(O6)-R1–R4（文献调研后，详见 §13.7；基座 O3/O6 待定）**：
  R1-Loss（1 折 2.5 h）→ R2-Refine（3–5 h）→ R3-Graph（<1 h）→ R4-HilbertROI（高成本，后置）。
  成功线相对当前基座：R1/R3 fold0 −0.05～−0.08 mm、R2 −0.12 mm 且 RCA ≤2.5，再补 3 折。
  **若 O6 3 折优于 O3，则 R1–R4 全部在 O6 上做。**
- 成功标准：
  - O2a 相对 E3-SS **2.67**（同编码器，只改融合）均值 ≤2.55 或配对 p<0.05；→ ❌ 2.78
  - O2b 相对 O1 **3.03**（同编码器，只改融合）均值 ≤2.80 或配对 p<0.05；→ ❌ 2.82（但三折均改善）
  - O3 相对 O2a **2.78**（同编码器、同融合，只改 Hilbert 分支）3 折均值 2.64，三折全部改善 ✅；
    相对 E3-SS 2.67 仅好 0.03，fold 2 略差，未达显著；
  - O4a/O4b 相对 O3 **2.64**（同 O3 骨架，只换块）3 折均值 ≤2.55 或三折稳定改善；
    → ❌ fold0 3.765 / 2.837，均变差，O4 路线停止；
  - 分割 E4 不退化（root ≥0.948 / calc ≥0.687）。
- Hilbert-only / SimMIM 对照暂不设成功标准，等最优架构后再补。

### 13.6 风险与待确认

| 风险 | 对策 |
|---|---|
| 参数量恢复后仍不涨（已发生） | O1 3.03 < E3-SS 2.67；O2b 2.82 仍不如 O2a 2.78 → 转 O3 改结构 |
| Hilbert 15.7M + dual ~141M 显存/时间上升 | batch 4 先测峰值；OOM 则 batch 2 + 梯度累积 |
| Mamba-2 / Hilbert 三向扫描的 kernel 兼容性 | 先冒烟；不行保留 Bi-Mamba v3 + Hilbert，不阻塞 O1/O2 |
| 2786 例预训练上大分支过拟合 | 监控下游；必要时加 dropout/weight decay 或缩短 SSL |
| 多尺度融合实现复杂 | ✅ 已做 gated 1×1；O2a −0.11 / O2b +0.21，增益有限 → O3 改分支结构，暂不换 cross-attention |
| O3 仅比 E3-SS 好 0.03，可能是噪声 | n=3 不显著；O4a/O4b/O5 也均未改善 → 不再堆块，下一步 E4 分割或 O6 |
| 扫描创新点被稀释 | 所有扫描变体只沿 **Hilbert 序列**（前向/反向/多向/多尺度），不引入 Z-order/Morton |
| 与旧实验不可比 | 旧 E3/E3-SS 数字保留；O1/O2 只与同折同 recipe 的新结果比 |

**待确认**：
1. O1 **只跑 SimSiam**；SimMIM 对照（E3-O1-MIM）等最优架构确定后再做。
2. O2 的融合用 gated 1×1 还是 cross-attention？默认 gated 1×1；cross-attention 作为 O2c。
3. 是否接受 dual 参数从 126.8M 增到 ~141M？本轮只跑 dual；Hilbert-only（O1-HSS）延后。
4. O3 已完成（2.64）；O4a/O4b/O5 均负（3.765 / 2.837 / 2.846）→ O6 SSL 运行中；
   等 O6 3 折结果后，基座 = O3/O6 中更优者，再按 §13.7 做
   E3-O3(O6)-R1 → R2 → R3 → R4。
   不再改扫描方向/Mamba 块。
5. 消融时机：E3-O1-MIM / E3-O1-HSS / Hilbert-only / 扫描消融等**最优架构确定后**再统一补。

### 13.7 文献调研与后续优化路线（基座待定：O3 / O6）

O4/O5 负结果后，**停止继续改扫描方向/Mamba 块**。调研 3D landmark、TAVI 主动脉瓣、
Mamba 扫描和 3D CT SSL 后，收敛为 **E3-O3(O6)-R1–R4** 四条方法级路线（R5 后置）。

> **重要：R1–R4 不绑定 O3。** 先看 O6（O3 + SimSiam 继续预训练）的 3 折结果：
> - 若 O6 优于 O3，则**后续全部以 O6 为基座**，R1–R4 直接在 O6 上做；
> - 若 O6 不优于 O3，再回到 O3。
> 下面所有“基座模型”都指 O3 / O6 中当前更好的那个，不再写死 O3。

核心判断：

1. **扫描方向不是瓶颈**：2025 Pattern Recognition 的 Mamba 扫描系统研究发现，简单扫描往往够用，
   Tri-scan 只在困难案例更好；我们的 O5 六向也负。AAMamba 的增量在 **ROI-guided token 选择**，
   不是更多朝向。
2. **主动脉瓣的瓶颈在 RCA/LCA 局部细节**：TAVI-PREP 报告 RCA 高度误差最大；FORSSMANN、
   下颌骨 CT、3D 头影测量都用两阶段粗到细，3D landmark 可到 1.4 mm。
3. **训练目标与 MRE 错位**：当前只监督 heatmap；EMD 正则在 3D landmark 上 1.77 vs SSE 2.30；
   soft-argmax + 坐标损失可以直接优化 mm 误差。
4. **5 点解剖关系可做轻量 graph refiner**：胸片 structural GNN、主动脉瓣 GNN 都有证据。

#### E3-O3(O6)-R1：soft-argmax 坐标 L1 + EMD 正则（P0，最便宜）

- **做法**：基座模型不变；训练时在 heatmap 上做局部 soft-argmax（只在 GT 附近窗口，避免全卷
  softmax 数值问题），把坐标换算到 mm，加 `L1(pred_mm, gt_mm)`；再加 distance-weighted EMD
  正则（λ≈0.2），保留现有 MSE/Dice/Wing。
- **依据**：EMD 正则 3D landmark 1.77 ± 1.48 mm，优于 SSE 2.30 / CE 2.35；BrainSignsNET
  用 3D soft-argmax；landmarker 工具包支持 local soft-argmax。
- **预期/成本**：0.05–0.2 mm；1 折约 2.5 h。
- **成功线**：相对当前基座 fold0 至少 −0.08 mm，再补 3 折。

#### E3-O3(O6)-R2：两阶段 ROI refiner（P1，潜力最大）

- **做法**：基座模型先出 5 个粗点 → 每点为中心裁 64³/96³ patch → 重采样到 1.0–1.5 mm 各向同性
  → 共享 3D refiner（landmark embedding）在 patch 内回归单点 heatmap/offset。训练时同时用
  GT 中心和预测中心裁 patch，桥接训练/推理分布；训练集的初始点用 out-of-fold 预测，避免泄漏。
- **依据**：下颌骨 CT 两阶段 3D U-Net MAE **1.40 ± 1.04 mm**；口腔颌面 multistage global–local；
  3D 头影测量 alignment→coarse→fine + Attention Voting；FORSSMANN/TAVI-PREP 都是两阶段，
  且 RCA 最难。
- **预期/成本**：0.1–0.3 mm，重点降 RCA；3–5 h。
- **成功线**：相对当前基座 fold0 至少 −0.12 mm 且 RCA ≤2.5，再补 3 折。

#### E3-O3(O6)-R3：5 点解剖图 refiner（P1，最轻量）

- **做法**：输入基座模型的 5 个初始坐标 + 两两距离/角度 + 热图峰值置信度，2 层 GNN/MLP 输出
  坐标 offset；损失为 L1 + 距离/角度一致性。训练样本用基座模型的 out-of-fold 预测。
- **依据**：胸片 U-Net→soft-argmax→GNN + 对称/顺序先验；MICCAI 2026 主动脉瓣 morphometry GNN。
- **预期/成本**：0.05–0.1 mm；<1 h（坐标已缓存）。
- **成功线**：相对当前基座 fold0 至少 −0.05 mm。

#### E3-O3(O6)-R4：ROI-guided Hilbert token 选择（P2，贴合核心创新）

- **做法**：用基座模型粗热图或主动脉根分割生成 soft ROI；只对 ROI 内的 token 做 Hilbert 展平/
  扫描（或先把 ROI 裁成 64³ 再走 Hilbert），减少背景 token 对序列的稀释。仍是 Hilbert 扫描，
  不引入 Z-order/Morton。
- **依据**：AAMamba “Not All Voxels Deserve Equal Tokens”：ROI-guided bidirectional Hilbert
  scanning，BraTS 84.2% Dice、5.7M 参数，去掉 Hilbert ordering 会掉点；Mamba 扫描研究也说明
  简单扫描够用，**token 选择比朝向数量更关键**。
- **预期/成本**：未知，可能 0.05–0.2 mm；工程量大（ROI 生成 + 变长序列 + 训练）。
- **前置条件**：R2-Refine 证明“ROI/局部细节”确实是瓶颈，再做。

#### E3-O3(O6)-R5：DINO/JEPA（P3，O6 无效再考虑）

- **依据**：FM-HCT（36 万例头颈 CT）直接对比 DINO vs MAE，DINO 在所有下游任务更好；
  SPECTRE 也是 DINO 风格 + SigLIP；3DINO 提供通用 3D SSL。反面证据是 UniSeg-CT 认为 MAE
  更擅长细结构，DINOv2 更擅长全局一致性。
- **成本**：DINO 约 1 周 / 4×A100-80GB；单卡 96GB 不现实。O6 的 SimSiam 是低成本替代；
  若 O6 无效，优先做 R1–R2，而不是直接上 DINO。
- **可借的小改动**：LoRA/Adapter 微调 Merlin 编码器（文献显示 PEFT 在 3D 分割上常优于全量
  微调），但当前 encoder lr 已很低，预期增益小于 R1/R2。

#### E3-O3(O6)-R1–R5 执行顺序与判定

1. **E3-O3(O6)-R1**（等 O6 释放 GPU）→ fold0 2.5 h；
2. **E3-O3(O6)-R2** → fold0 3–5 h，重点看 RCA；
3. **E3-O3(O6)-R3** → 在基座模型初始点上训练，<1 h；
4. **E3-O3(O6)-R4** → 仅当 R2 证明 ROI 有效；
5. **E3-O3(O6)-R5** → 最后，且需要多卡/长时间预算。

判定统一：先 1 折筛选；R1/R3 相对当前基座 fold0 至少 −0.05～−0.08 mm、R2 至少 −0.12 mm
才算有信号，再补 3 折；否则停止该路线。不要一次上多个变量。

**当前基座决策**：O6 3 折结果出来后，若 O6 均值 < O3 的 2.64，则 R1–R4 全部基于 O6；
否则基于 O3。不要在 O6 结果未出前把 R1–R4 写成 O3 专属。

### 参考

- SegMamba: [arXiv:2401.13560](https://arxiv.org/abs/2401.13560) · [ge-xing/SegMamba](https://github.com/ge-xing/SegMamba)
- Mamba 医学影像综述: [arXiv:2410.02362](https://arxiv.org/abs/2410.02362)
- Hilbert-Mamba / HMCA: [arXiv:2512.24013](https://arxiv.org/abs/2512.24013)
- Rad-JEPA 3D: [arXiv:2607.26196](https://arxiv.org/abs/2607.26196)
- DM-SegNet: [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S009784932500175X)
- HMC-Transducer: [npj Digital Medicine](https://link.springer.com/article/10.1038/s41746-026-02361-7)
- GALR: [IEEE](https://xplorestaging.ieee.org/document/11357217)
- U-Mamba: [bowang-lab/U-Mamba](https://github.com/bowang-lab/U-Mamba)
- Swin-UMamba: [JiarunLiu/Swin-UMamba](https://github.com/JiarunLiu/Swin-UMamba)

R1–R5 相关：
- EMD-Regularized Heatmap Regression (MICCAI 2026 PIPPI): [paper](https://papers.miccai.org/miccai-2026-sat/PIPPI_016.html)
- BrainSignsNET 3D landmark + soft-argmax: [medRxiv](https://www.medrxiv.org/content/10.1101/2025.07.31.25332457v1.full)
- landmarker 2D/3D toolkit: [SoftwareX](https://www.sciencedirect.com/science/article/pii/S2352711025001323)
- Two-stage mandibular landmark (1.40 mm): [CMPB](https://www.sciencedirect.com/science/article/pii/S0169260725005292)
- Multistage global–local 3D landmark: [IEEE](https://ieeexplore.ieee.org/document/11007031)
- Attention Voting for 3D Cephalometric Landmarks: [MICCAI 2026](https://papers.miccai.org/miccai-2026-sat/paper/ODIN_006.pdf)
- Structural Relations for Chest X-Ray Landmarks: [MDPI](https://www.mdpi.com/2079-9292/15/3/589)
- GNNs for Aortic Valve Morphometry: [MICCAI 2026](https://papers.miccai.org/miccai-2026/paper/5465_paper.pdf)
- TAVI-PREP (RCA error largest): [JACC](https://www.jacc.org/doi/10.1016/j.jacc.2023.09.395)
- FORSSMANN two-stage TAVR CT: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10507199/)
- AAMamba ROI-guided Hilbert scanning: [OpenReview](https://openreview.net/forum?id=F32Cp3C4j4)
- Mamba scan analysis (Pattern Recognition 2025): [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0031320325013640)
- FM-HCT DINO vs MAE (Nature BME 2026): [Nature](https://www.nature.com/articles/s41551-026-01668-w)
- SPECTRE 3D CT SSL (CVPR 2026): [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Claessens_Scaling_Self-Supervised_and_Cross-Modal_Pretraining_for_Volumetric_CT_Transformers_CVPR_2026_paper.html)
- 3DINO: [npj Digital Medicine](https://www.nature.com/articles/s41746-025-01668-w)
- Mamba-UNet: [ChrisWangYB/Mamba-UNet](https://github.com/ChrisWangYB/Mamba-UNet)
- Jamba / Samba / Zamba / Hymba / Mamba-2：2024–2025 的 hybrid SSM-Transformer 工作（Jamba 采用 7:1 Mamba:Attention + MoE；Samba 采用 Mamba + 滑动窗口注意力）。

---

## 附：环境

```
~/anaconda3                      # Anaconda3-2025.12-1
conda activate ctafdm            # python 3.12, torch 2.9.1+cu128, monai 1.6.2, SimpleITK, nibabel,
                                 # TotalSegmentator 2.18.0
```

- Blackwell（sm_120）必须 cu128 及以上；`pypi.org` / `download.pytorch.org` 直连不通，走 tuna。
- TotalSegmentator 依赖的 nnunetv2 新版声明 `torch!=2.9.*`，装法是
  `nnunetv2==2.6.4 --no-deps` + `torchvision==0.24.1 timm --no-deps`，保住 torch 2.9.1。
- release 数据 420 下游 + 2790 预训练全部在 `/media/dell/.../valve_release_v1_20261113`。
