"""Merlin I3ResNet 编码器 + SegResNetDS 式解码器（E2 / E3 用）。

- 编码器：Merlin release checkpoint 的 `encode_image.i3_resnet.*`（ResNet-152 膨胀成 3D）
- 输入轴序 `(B, 1, X, Y, Z)`：I3ResNet 内部把最后一维当深度，正好是 Merlin 的 `(H, W, D)` 约定，
  返回的 skip 也换回同样的 `(B, C, X, Y, Z)`，不用在外部再 permute
- 解码器照 MONAI SegResNetDS 的设计（E0 用的就是它）：反卷积上采样、skip 相加而不是拼接、
  残差块。第一版用的是 trilinear + concat + 非残差块，val MRE 卡在 ~20 mm 不动，
  E0 同期已经到 6.4 mm，所以换成本版
- 编码器 Z 方向只降 4 次（160→10），X/Y 降 5 次；解码器最后两级只在 X/Y 上 2×
- 编码器 BN 是否 eval 由调用方决定：默认 eval + affine 冻结；E2 的 AdaBN 变体（`train()`
 保持 BN train）用 CTA 数据重新估计 running stats，实测比冻结 BN 好很多
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

_REPO = Path(__file__).resolve().parents[1]


def _load_i3res():
    """只加载 Merlin 的 i3res.py / inflate.py。

    `merlin` 包的 __init__ 会连带导入 transformers / nltk（文本编码器），训练用不到。
    这里给 'merlin.models' 造一个空壳父包，直接把两个文件按路径加载进 sys.modules。
    """
    root = _REPO / "Merlin" / "merlin" / "models"
    for n in ("merlin", "merlin.models"):
        m = sys.modules.setdefault(n, types.ModuleType(n))
        m.__path__ = []

    def load(name, fn):
        spec = importlib.util.spec_from_file_location(name, root / fn)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    sys.modules["merlin.models"].inflate = load("merlin.models.inflate", "inflate.py")
    return load("merlin.models.i3res", "i3res.py").I3ResNet


I3ResNet = _load_i3res()

DEFAULT_CKPT = _REPO / "Merlin/merlin/models/checkpoints/i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt"


def build_encoder(ckpt=None, scratch=False) -> I3ResNet:
    # 只用 resnet152 的结构；权重随后被 Merlin checkpoint 全部覆盖，不下载 ImageNet 权重
    enc = I3ResNet(torchvision.models.resnet152(weights=None), class_nb=1692,
                   conv_class=True, return_skips=True)
    if scratch:
        return enc
    sd = torch.load(Path(ckpt) if ckpt else DEFAULT_CKPT, map_location="cpu")
    p = "encode_image.i3_resnet."
    enc.load_state_dict({k[len(p):]: v for k, v in sd.items() if k.startswith(p)},
                        strict=True)
    for m in enc.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
            for q in m.parameters():
                q.requires_grad_(False)
    return enc


class ResBlock(nn.Module):
    """SegResBlock：norm→act→conv ×2 + identity。"""

    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv3d(ch, ch, 3, padding=1, bias=False)
        self.n1 = nn.InstanceNorm3d(ch, affine=True)
        self.conv2 = nn.Conv3d(ch, ch, 3, padding=1, bias=False)
        self.n2 = nn.InstanceNorm3d(ch, affine=True)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        y = self.conv1(self.act(self.n1(x)))
        y = self.conv2(self.act(self.n2(y)))
        return y + x


class GatedFusion(nn.Module):
    """把 Hilbert 某一级特征 gated 注入 Merlin 解码器同级特征。

    y: (B, c_y, ...), h: (B, c_h, ...) -> y + sigmoid(gate([y,h])) * proj_h(h)
    proj_h 零初始化：训练起点等于 Merlin-only。
    """

    def __init__(self, c_y, c_h, c_out):
        super().__init__()
        self.proj_h = nn.Conv3d(c_h, c_out, 1)
        self.gate = nn.Conv3d(c_y + c_h, c_out, 1)
        nn.init.zeros_(self.proj_h.weight)
        nn.init.zeros_(self.proj_h.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, y, h):
        if h.shape[2:] != y.shape[2:]:
            h = F.interpolate(h, size=y.shape[2:], mode="trilinear",
                              align_corners=False)
        g = torch.sigmoid(self.gate(torch.cat([y, h], dim=1)))
        return y + g * self.proj_h(h)


def _deconv(cin, cout, xy_only):
    if xy_only:   # Z 已经满分辨率，只放大 X/Y（decoder 里张量是 (X,Y,Z)，卷积按 dim2,3,4 看）
        return nn.ConvTranspose3d(cin, cout, (3, 3, 1), (2, 2, 1),
                                  padding=(1, 1, 0), output_padding=(1, 1, 0), bias=False)
    return nn.ConvTranspose3d(cin, cout, 3, 2, padding=1, output_padding=1, bias=False)


class MerlinUNet(nn.Module):
    SKIP_CH = (1024, 512, 256, 64, 3)          # layer3, layer2, layer1, conv1, 原始输入

    def __init__(self, out_channels=5, widths=(256, 128, 64, 32, 16), ckpt=None,
                 adabn=False, dual=False, scratch=False,
                 hilbert_dims=(16, 32, 64, 128), fusion="bottleneck",
                 o3=False, o4=False, o4b=False, o5=False, r4=False):
        super().__init__()
        assert len(widths) == 5
        self.adabn = adabn
        self.dual = dual
        self.scratch = scratch
        self.fusion = fusion
        self.o3 = o3 or o4 or o4b or o5 or r4
        self.o4 = o4
        self.o4b = o4b
        self.o5 = o5
        self.r4 = r4
        self._roi_grid = {}
        assert not (o3 or o4 or o4b or o5 or r4) or (dual and fusion == "multi"), \
            "O3/O4/O5/R4 基于 O2a：需要 dual=True 且 fusion='multi'"
        self.encoder = build_encoder(ckpt, scratch=scratch)
        self.proj = nn.Conv3d(2048, widths[0], 1)
        dec = tuple(widths[1:]) + (widths[-1],)      # 5 级输出通道：128/64/32/16/16
        if dual:
            # HilbertMamba 只在 dual 路径 import；E0/E2 不需要 mamba_ssm
            from valve_train.hilbert_mamba import HilbertBranch
            self.hilbert = HilbertBranch(
                dims=hilbert_dims,
                scan="six" if o5 else ("tri" if (o3 or o4 or o4b or r4) else "bi"),
                fue=(o3 or o4 or o4b or o5 or r4),
                attn=o4, mamba2=o4b, learn_scan=o5, roi=r4)
            if fusion == "multi":
                d0, d1, d2, d3 = hilbert_dims
                # bottleneck + 三个中间级：7×7×10 / 14×14×20 / 28×28×40 / 56×56×80
                self.h_fuse = nn.ModuleList([
                    GatedFusion(widths[0], d3, widths[0]),
                    GatedFusion(dec[0], d2, dec[0]),
                    GatedFusion(dec[1], d1, dec[1]),
                    GatedFusion(dec[2], d0, dec[2]),
                ])
            else:
                self.hilbert_proj = nn.Conv3d(self.hilbert.out_dim, widths[0], 1)
                # 零初始化：训练起点严格等于 Merlin-only（Hilbert 侧贡献为 0）
                nn.init.zeros_(self.hilbert_proj.weight)
                nn.init.zeros_(self.hilbert_proj.bias)
        # Z 只降了 4 次（160→10），前 4 级要 2×，只有最后一级只在 X/Y 上 2×
        self.up = nn.ModuleList([_deconv(widths[i], dec[i], xy_only=False)
                                 for i in range(4)]
                                + [_deconv(dec[-1], dec[-1], xy_only=True)])
        self.skip_proj = nn.ModuleList(nn.Conv3d(c, w, 1)
                                       for c, w in zip(self.SKIP_CH, dec))
        self.blocks = nn.ModuleList(ResBlock(w) for w in dec)
        self.head = nn.Conv3d(dec[-1], out_channels, 1)
        # 热图极稀疏：从"背景≈0"起步。否则 sigmoid(0)=0.5 的初始背景要靠 Adam 慢慢压，
        # 实测 5 个 epoch 都压不下来（E0 的 SegResNetDS 自己很快压下去了，这个解码器不会）。
        # 权重零初始化：5 个通道起点完全一致，由各自 GT 的梯度分化。随机权重会让某个通道
        # 一开始就偏向错误的 blob，sigmoid 饱和后整条通道死掉（实测 LCA 通道 max prob 0.04）。
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, -4.0)

    def train(self, mode=True):
        super().train(mode)
        # 编码器 BN 默认 eval（用 Merlin 的 running stats）；--adabn 保持 train，
        # 用 CTA 数据重估统计量（实测比冻结 BN 好很多）
        if mode and not self.adabn and not self.scratch:
            for m in self.encoder.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def _roi_align(self, h, out_shape, in_shape):
        """把 ROI 128³ 的 Hilbert 特征采样回全卷解码器网格（ROI 外为 0）。"""
        key = (tuple(out_shape), tuple(in_shape), h.device, h.dtype)
        grid = self._roi_grid.get(key)
        if grid is None:
            X, Y, Z = in_shape
            Xo, Yo, Zo = out_shape
            dev, dt = h.device, h.dtype
            cx, cy, cz = (X - 1) / 2.0, (Y - 1) / 2.0, (Z - 1) / 2.0
            hx, hy, hz = 40.0, 40.0, 20.0          # 120 mm ROI @ 1.5/1.5/3.0
            xs = (torch.arange(Xo, device=dev, dtype=dt) + 0.5) * (X / Xo) - 0.5
            ys = (torch.arange(Yo, device=dev, dtype=dt) + 0.5) * (Y / Yo) - 0.5
            zs = (torch.arange(Zo, device=dev, dtype=dt) + 0.5) * (Z / Zo) - 0.5
            ux = (xs - cx) / hx
            uy = (ys - cy) / hy
            uz = (zs - cz) / hz
            GX, GY, GZ = torch.meshgrid(ux, uy, uz, indexing="ij")
            # grid_sample 最后一维 (W_in=Z, H_in=Y, D_in=X)
            grid = torch.stack([GZ, GY, GX], dim=-1).unsqueeze(0)
            self._roi_grid[key] = grid
        grid = grid.expand(h.shape[0], -1, -1, -1, -1)
        return F.grid_sample(h, grid, mode="bilinear", padding_mode="zeros",
                             align_corners=True)

    def forward(self, x, return_feat=False):
        # 下游数据是 LPS，Merlin 预处理是 RAS：翻转 X/Y 两轴对齐，输出再翻回来。
        x = torch.flip(x, dims=(2, 3))
        in_shape = tuple(x.shape[2:])
        _, _, skips = self.encoder(x)           # skips: [输入, conv1, layer1..4]
        y = self.proj(skips[5])
        f_h = None
        if self.dual:
            if self.fusion == "multi":
                outs_h = self.hilbert.forward_all(x)
                h0 = self._roi_align(outs_h[3], y.shape[2:], in_shape) \
                    if self.r4 else outs_h[3]
                y = self.h_fuse[0](y, h0)
                f_h = h0.mean(dim=(2, 3, 4))
            else:
                h = self.hilbert(x)
                h = F.interpolate(h, size=skips[5].shape[2:], mode="trilinear",
                                  align_corners=False)
                y = y + self.hilbert_proj(h)
                f_h = h.mean(dim=(2, 3, 4))
        for i, skip in enumerate(skips[4::-1]):
            y = self.up[i](y) + self.skip_proj[i](skip)
            y = self.blocks[i](y)
            if self.dual and self.fusion == "multi" and i < 3:
                h = self._roi_align(outs_h[2 - i], y.shape[2:], in_shape) \
                    if self.r4 else outs_h[2 - i]
                y = self.h_fuse[i + 1](y, h)
        out = torch.flip(self.head(y), dims=(2, 3))
        if return_feat:
            return out, skips[5].mean(dim=(2, 3, 4)), f_h
        return out

    def forward_ssl(self, x):
        """SimSiam 用：只算两分支全局特征，不走解码器。"""
        x = torch.flip(x, dims=(2, 3))
        _, _, skips = self.encoder(x)
        f_m = skips[5].mean(dim=(2, 3, 4))
        if not self.dual:
            return f_m, None
        return f_m, self.hilbert(x).mean(dim=(2, 3, 4))


def load_encoder_ckpt(model: nn.Module, path) -> None:
    """加载预训练权重：兼容 `encoder_dual.pth`（merlin./hilbert./fuse.）和旧 E3c。

    - dual checkpoint：Merlin 严格加载；有 hilbert./fuse. 就一起加载；
      没有（旧 E3c）则只加载 Merlin，Hilbert 保持随机初始化。
    - 旧 E3c：键带 `encode_image.i3_resnet.` 前缀，直接给 encoder。
    """
    sd = torch.load(path, map_location="cpu")
    if any(k.startswith("merlin.") for k in sd):
        p = "merlin."
        model.encoder.load_state_dict(
            {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}, strict=True)
        if getattr(model, "dual", False):
            if any(k.startswith("hilbert.") for k in sd):
                p = "hilbert."
                sd_h = {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}
                if getattr(model, "o4b", False):
                    # Mamba2 的块结构与 Mamba1 v3 完全不同：跳过所有 stages/attention，
                    # 只加载 downsample / GSC / MLP / norm。
                    sd_h = {k: v for k, v in sd_h.items()
                            if not k.startswith("encoder.stages.")
                            and not k.startswith("encoder.token_attn.")}
                    missing, unexpected = model.hilbert.load_state_dict(sd_h, strict=False)
                    bad = [k for k in missing
                           if not k.startswith("encoder.stages.")
                           and not k.startswith("encoder.token_attn.")]
                    if unexpected or bad:
                        raise RuntimeError(
                            f"hilbert ckpt 不匹配: missing={bad[:5]} unexpected={unexpected[:5]}")
                    print(f"hilbert ckpt: O4b 跳过 stages/attention，"
                          f"{len(missing)} 个参数随机初始化")
                else:
                    missing, unexpected = model.hilbert.load_state_dict(sd_h, strict=False)
                    bad = [k for k in missing
                           if not (k.startswith("encoder.token_attn.")
                                   or k.endswith(".scan_logits"))]
                    if unexpected or bad:
                        raise RuntimeError(
                            f"hilbert ckpt 不匹配: missing={bad[:5]} unexpected={unexpected[:5]}")
                    if missing:
                        print(f"hilbert ckpt: {len(missing)} 个新增参数（O4/O5）随机初始化")
            if hasattr(model, "hilbert_proj") and any(k.startswith("fuse.") for k in sd):
                p = "fuse."
                model.hilbert_proj.load_state_dict(
                    {k[len(p):]: v for k, v in sd.items() if k.startswith(p)},
                    strict=True)
        return

    p = "encode_image.i3_resnet."
    if any(k.startswith(p) for k in sd):
        model.encoder.load_state_dict(
            {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}, strict=True)
        return
    raise SystemExit(f"无法识别 encoder checkpoint 格式: {path}")
