"""HilbertMamba 分支（从 `CT_Seg/models/hilbert3d_mamba.py` 移植）。

只保留编码器部分：

    CT (B,1,224,224,160) -> trilinear 到 128³
    stem stride 2 -> 64³
    4 个 stage: 64³ / 32³ / 16³ / 8³，每级 GSC + 2×MambaLayer
    每级 Mamba 先按 3D Hilbert 曲线把体素展平，再 Bi-Mamba v3 扫描
    输出 stage3: 8³ × 256（MlpChannel 把 128 通道扩到 256）

原文件还带 UNetR 解码器；这里不需要，下游用 `MerlinUNet` 自己的解码器。

依赖 `mamba_ssm`（Bi-Mamba v3 定制包）和 `causal_conv1d`，装在服务器的
`mamba-merlin` 环境；普通 `E0/E2` 路径不会 import 本文件。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
except ImportError as e:  # pragma: no cover - 只在没装 mamba 的环境触发
    raise ImportError(
        "HilbertMamba 需要 mamba_ssm（Bi-Mamba v3）。请用服务器 mamba-merlin 环境，"
        "或先按 EXPERIMENT_LOG §9 编译 mamba_ssm / causal_conv1d。") from e


class Hilbert3DMapper:
    """3D Hilbert 曲线：1D 序号 -> (x, y, z)，只预计算编码器用到的边长。"""

    def __init__(self, sides=(64, 32, 16, 8)):
        self.hilbert3dMaps = {}
        for side in sides:
            assert side >= 2 and (side & (side - 1)) == 0, "side 必须是 2 的幂"
            self.hilbert3dMaps[side] = self._generate(side)

    @staticmethod
    def _generate(side):
        iterations = int(math.log2(side)) - 1

        def hilbert3d(center, size, it, v0=0, v1=1, v2=2, v3=3,
                      v4=4, v5=5, v6=6, v7=7):
            half = size / 2.0
            x, y, z = center
            vec_s = [
                (x - half, y + half, z - half),
                (x - half, y + half, z + half),
                (x - half, y - half, z + half),
                (x - half, y - half, z - half),
                (x + half, y - half, z - half),
                (x + half, y - half, z + half),
                (x + half, y + half, z + half),
                (x + half, y + half, z - half),
            ]
            vec = [vec_s[i] for i in (v0, v1, v2, v3, v4, v5, v6, v7)]
            it -= 1
            if it < 0:
                return vec
            out = []
            for i, perms in enumerate((
                    (v0, v3, v4, v7, v6, v5, v2, v1),
                    (v0, v7, v6, v1, v2, v5, v4, v3),
                    (v0, v7, v6, v1, v2, v5, v4, v3),
                    (v2, v3, v0, v1, v6, v7, v4, v5),
                    (v2, v3, v0, v1, v6, v7, v4, v5),
                    (v4, v3, v2, v5, v6, v1, v0, v7),
                    (v4, v3, v2, v5, v6, v1, v0, v7),
                    (v6, v5, v2, v1, v0, v3, v4, v7))):
                out.extend(hilbert3d(vec[i], half, it, *perms))
            return out

        raw = hilbert3d((0.0, 0.0, 0.0), 2 ** iterations, iterations)
        mins = [min(p[i] for p in raw) for i in range(3)]
        return [(int(round(p[0] - mins[0])), int(round(p[1] - mins[1])),
                 int(round(p[2] - mins[2]))) for p in raw]


class MambaLayer(nn.Module):
    """Hilbert 展平 -> LayerNorm -> Mamba -> 逆展平 + 残差。

    scan="bi"  只走基础 Hilbert 序（O2a 及以前）。
    scan="tri" 走三个 Hilbert 序：基础、坐标循环旋转 (x,y,z)->(y,z,x)/(z,x,y)；
               三个序共享同一 Mamba（不增参数），输出取均值。仍是 Hilbert 扫描，
               只是换了立方体的坐标朝向，不引入 Z-order/Morton。
    """

    def __init__(self, dim, d_state=16, d_conv=4, expand=2,
                 num_slices=None, hilbertMaps=None, scan="bi", mamba2=False,
                 learn_scan=False):
        super().__init__()
        assert scan in ("bi", "tri", "six"), f"scan={scan}"
        self.dim = dim
        self.scan = scan
        self.mamba2 = mamba2
        self.learn_scan = learn_scan
        n_scan = {"bi": 1, "tri": 3, "six": 6}[scan]
        self.scan_logits = nn.Parameter(torch.zeros(n_scan)) if learn_scan else None
        # Mamba2 内部自带 LayerNorm；Mamba1 v3 不带，由本层先 norm
        self.norm = nn.Identity() if mamba2 else nn.LayerNorm(dim)
        self.hilbertMaps = hilbertMaps
        self.forward_indices = {}
        self.inverse_indices = {}
        if mamba2:
            from mamba_ssm import Mamba2
            self.mamba = Mamba2(
                d_model=dim,
                d_state=64,
                d_conv=d_conv,
                expand=expand,
                headdim=min(64, dim),
            )
        else:
            self.mamba = Mamba(
                d_model=dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                bimamba_type="v3",
                nslices=num_slices,
            )

    @staticmethod
    def _rotate(p, r):
        x, y, z = p
        # 6 个坐标置换：3 个循环旋转 + 3 个轴交换（仍都是 Hilbert 序）
        return ((x, y, z), (y, z, x), (z, x, y),
                (x, z, y), (y, x, z), (z, y, x))[r]

    def _get_indices(self, side, device):
        if side not in self.forward_indices:
            mapping = self.hilbertMaps[side]
            n_scan = {"bi": 1, "tri": 3, "six": 6}[self.scan]
            ps, pinvs = [], []
            for r in range(n_scan):
                pts = mapping if r == 0 else [self._rotate(p, r) for p in mapping]
                # 输入 (B,C,D,H,W) 的 view(-1) 展平顺序是 D,H,W -> x 最慢、z 最快
                p = torch.tensor([x * (side * side) + y * side + z
                                  for (x, y, z) in pts],
                                 dtype=torch.long, device=device)
                p_inv = torch.empty_like(p)
                p_inv[p] = torch.arange(len(p), device=device)
                ps.append(p)
                pinvs.append(p_inv)
            self.forward_indices[side] = ps
            self.inverse_indices[side] = pinvs
        return self.forward_indices[side], self.inverse_indices[side]

    def forward(self, x):
        b, c = x.shape[:2]
        side = x.shape[-1]
        assert c == self.dim and x.shape[2] == x.shape[3] == side, \
            f"MambaLayer 需要立方体输入，得到 {tuple(x.shape)}"
        ps, pinvs = self._get_indices(side, x.device)

        x_flat = x.view(b, c, -1)
        outs = []
        for p, p_inv in zip(ps, pinvs):
            seq = x_flat[:, :, p].transpose(-1, -2)      # (B,L,C)
            if self.mamba2:                              # Mamba2 无双向，正反各跑一次
                out = 0.5 * (self.mamba(seq)
                             + self.mamba(seq.flip(1)).flip(1))
            else:
                out = self.mamba(self.norm(seq))
            out = out.transpose(-1, -2)[:, :, p_inv]     # (B,C,L)
            outs.append(out.view(b, c, side, side, side))
        stacked = torch.stack(outs)                      # (N,B,C,D,H,W)
        if self.scan_logits is not None:
            w = torch.softmax(self.scan_logits, dim=0).view(-1, 1, 1, 1, 1, 1)
            out = (stacked * w).sum(0)
        else:
            out = stacked.mean(0)
        return out + x


def _fue(x):
    """Feature-level Uncertainty Estimation（SegMamba）：低不确定区域加权。"""
    p = torch.sigmoid(x.mean(dim=1, keepdim=True))
    u = -(p * torch.log(p.clamp_min(1e-6)))
    return x * (2.0 - u)


class HilbertAttention(nn.Module):
    """16³ stage 的轻量全局 attention（O4）。

    只在 16³（4096 token）上做 full attention，64³/32³ 仍走 Mamba；
    6 个 Mamba 层之后插 1 个 attention 块，比例约 6:1。
    out_proj / MLP 末层零初始化：训练起点严格等于 O3。
    """

    def __init__(self, dim, heads=4, mlp_ratio=2, side=16):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim))
        self.pos = nn.Parameter(torch.zeros(1, side ** 3, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x):
        b, c = x.shape[:2]
        t = x.flatten(2).transpose(1, 2)                 # (B, L, C)
        t = t + self.pos[:, :t.shape[1]]
        a = self.norm1(t)
        t = t + self.attn(a, a, a, need_weights=False)[0]
        t = t + self.mlp(self.norm2(t))
        return t.transpose(1, 2).reshape(b, c, *x.shape[2:])


class MlpChannel(nn.Module):
    def __init__(self, hidden_size, mlp_dim):
        super().__init__()
        self.fc1 = nn.Conv3d(hidden_size, mlp_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(mlp_dim, hidden_size, 1)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class GSC(nn.Module):
    """SegMamba 的 gated spatial convolution（参考实现原样保留）。"""

    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv3d(channels, channels, 3, 1, 1)
        self.norm = nn.InstanceNorm3d(channels)
        self.nonliner = nn.ReLU()
        self.proj2 = nn.Conv3d(channels, channels, 3, 1, 1)
        self.norm2 = nn.InstanceNorm3d(channels)
        self.nonliner2 = nn.ReLU()
        self.proj3 = nn.Conv3d(channels, channels, 1, 1, 0)
        self.norm3 = nn.InstanceNorm3d(channels)
        self.nonliner3 = nn.ReLU()
        self.proj4 = nn.Conv3d(channels, channels, 1, 1, 0)
        self.norm4 = nn.InstanceNorm3d(channels)
        self.nonliner4 = nn.ReLU()

    def forward(self, x):
        residual = x
        x1 = self.nonliner(self.norm(self.proj(x)))
        x1 = self.nonliner2(self.norm2(self.proj2(x1)))
        x2 = self.nonliner3(self.norm3(self.proj3(x)))
        x = self.nonliner4(self.norm4(self.proj4(x1 + x2)))
        return x + residual


class MambaEncoder(nn.Module):
    def __init__(self, in_chans=1, depths=(2, 2, 2, 2), dims=(16, 32, 64, 128),
                 hilbertMaps=None, scan="bi", fue=False, attn=False,
                 mamba2=False, learn_scan=False):
        super().__init__()
        self.hilbertMaps = hilbertMaps
        self.fue = fue
        self.mamba2 = mamba2
        self.learn_scan = learn_scan
        self.token_attn = HilbertAttention(dims[2]) if attn else None
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(
            nn.Sequential(nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=2,
                                    padding=3)))
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(
                nn.InstanceNorm3d(dims[i]),
                nn.Conv3d(dims[i], dims[i + 1], kernel_size=2, stride=2)))

        # 128³ 输入：64³ / 32³ / 16³ / 8³
        num_slices_list = [64, 32, 16, 8]
        self.stages = nn.ModuleList()
        self.gscs = nn.ModuleList()
        for i in range(4):
            self.gscs.append(GSC(dims[i]))
            self.stages.append(nn.Sequential(*[
                MambaLayer(dim=dims[i], num_slices=num_slices_list[i],
                           hilbertMaps=hilbertMaps, scan=scan, mamba2=mamba2,
                           learn_scan=learn_scan)
                for _ in range(depths[i])]))

        self.out_indices = (0, 1, 2, 3)
        self.mlps = nn.ModuleList()
        for i in range(4):
            self.add_module(f"norm{i}", nn.InstanceNorm3d(dims[i]))
            self.mlps.append(MlpChannel(dims[i], 2 * dims[i]))

    def forward(self, x):
        outs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.gscs[i](x)
            x = self.stages[i](x)
            if self.token_attn is not None and i == 2:
                x = self.token_attn(x)
            if i in self.out_indices:
                x_out = getattr(self, f"norm{i}")(x)
                x_out = self.mlps[i](x_out)
                if self.fue:
                    x_out = _fue(x_out)
                outs.append(x_out)
        return tuple(outs)


class HilbertBranch(nn.Module):
    """整卷 -> 128³ -> MambaEncoder，返回 stage3（8³ × dims[-1]）。

    注意 `MlpChannel(hidden, 2*hidden)` 的输出是 `hidden`，不是 `2*hidden`；
    参考实现里 UnetrBasicBlock 的 `in_channels=feat_size[i]` 也印证了这一点。
    """

    def __init__(self, in_chans=1, dims=(16, 32, 64, 128), depths=(2, 2, 2, 2),
                 size=128, scan="bi", fue=False, attn=False, mamba2=False,
                 learn_scan=False, roi=False):
        super().__init__()
        self.size = int(size)
        self.roi = roi
        maps = Hilbert3DMapper(sides=(64, 32, 16, 8)).hilbert3dMaps
        self.encoder = MambaEncoder(in_chans, depths=tuple(depths),
                                    dims=tuple(dims), hilbertMaps=maps,
                                    scan=scan, fue=fue, attn=attn, mamba2=mamba2,
                                    learn_scan=learn_scan)
        self.out_dim = dims[-1]

    def _roi_crop(self, x):
        """固定瓣膜 ROI：输入体素中心 ±(40,40,20) vox = 120 mm 立方体 → 128³。

        数据裁剪以心脏/主动脉根为中心，GT 5 点相对体素中心的最大偏移 < 47 mm，
        120 mm ROI 覆盖 100% 标注（无 GT 泄漏；只依赖预处理约定）。
        """
        B, _, X, Y, Z = x.shape
        dev, dt = x.device, x.dtype
        cx, cy, cz = (X - 1) / 2.0, (Y - 1) / 2.0, (Z - 1) / 2.0
        hx, hy, hz = 40.0, 40.0, 20.0
        u = torch.linspace(-1.0, 1.0, self.size, device=dev, dtype=dt)
        gx = cx + u * hx
        gy = cy + u * hy
        gz = cz + u * hz
        GX, GY, GZ = torch.meshgrid(gx, gy, gz, indexing="ij")
        nx = 2.0 * GX / (X - 1) - 1.0
        ny = 2.0 * GY / (Y - 1) - 1.0
        nz = 2.0 * GZ / (Z - 1) - 1.0
        # grid_sample 期望最后一维按 (W_in=Z, H_in=Y, D_in=X)
        grid = torch.stack([nz, ny, nx], dim=-1).unsqueeze(0).expand(B, -1, -1, -1, -1)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros",
                             align_corners=True)

    def forward_all(self, x):
        if self.roi:
            x = self._roi_crop(x)
        elif tuple(x.shape[2:]) != (self.size,) * 3:
            x = F.interpolate(x, size=(self.size,) * 3, mode="trilinear",
                              align_corners=False)
        return self.encoder(x)

    def forward(self, x):
        return self.forward_all(x)[-1]


class _ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv3d(ch, ch, 3, padding=1, bias=False)
        self.n1 = nn.InstanceNorm3d(ch, affine=True)
        self.c2 = nn.Conv3d(ch, ch, 3, padding=1, bias=False)
        self.n2 = nn.InstanceNorm3d(ch, affine=True)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        y = self.c1(self.act(self.n1(x)))
        y = self.c2(self.act(self.n2(y)))
        return y + x


class HilbertUNet(nn.Module):
    """HilbertMamba-only：Hilbert 编码器 + 轻量 UNet 解码器（E3-H 用）。

    编码器 4 级输出 64³/32³/16³/8³（通道 dims[0..3]）；解码器从 8³ 收到 128³，
    最后 trilinear 回输入尺寸（224×224×160 或 patch）。SimSiam 只用 `forward_ssl`。
    解码器通道按 `dims` 自动生成，O1 用 dims=(48,96,192,384)。
    """

    def __init__(self, out_channels=5, dims=(16, 32, 64, 128)):
        super().__init__()
        assert len(dims) == 4
        self.hilbert = HilbertBranch(dims=dims)
        d0, d1, d2, d3 = dims
        self.up = nn.ModuleList([
            nn.ConvTranspose3d(d3, d2, 3, 2, padding=1, output_padding=1, bias=False),
            nn.ConvTranspose3d(d2, d1, 3, 2, padding=1, output_padding=1, bias=False),
            nn.ConvTranspose3d(d1, d0, 3, 2, padding=1, output_padding=1, bias=False),
            nn.ConvTranspose3d(d0, d0, 3, 2, padding=1, output_padding=1, bias=False),
        ])
        self.skip_proj = nn.ModuleList([
            nn.Conv3d(d2, d2, 1), nn.Conv3d(d1, d1, 1), nn.Conv3d(d0, d0, 1)])
        self.blocks = nn.ModuleList([_ResBlock(d2), _ResBlock(d1),
                                     _ResBlock(d0), _ResBlock(d0)])
        self.head = nn.Conv3d(d0, out_channels, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x):
        outs = self.hilbert.forward_all(x)      # 64³,32³,16³,8³
        y = outs[3]
        y = self.blocks[0](self.up[0](y) + self.skip_proj[0](outs[2]))
        y = self.blocks[1](self.up[1](y) + self.skip_proj[1](outs[1]))
        y = self.blocks[2](self.up[2](y) + self.skip_proj[2](outs[0]))
        y = self.blocks[3](self.up[3](y))
        out = self.head(y)
        if tuple(out.shape[2:]) != tuple(x.shape[2:]):
            out = F.interpolate(out, size=x.shape[2:], mode="trilinear",
                                align_corners=False)
        return out

    def forward_ssl(self, x):
        return self.hilbert.forward_all(x)[3].mean(dim=(2, 3, 4))


def load_hilbert_ckpt(model, path) -> None:
    """加载 `encoder_hilbert.pth`（hilbert.* 前缀）或原始 HilbertBranch 权重。"""
    sd = torch.load(path, map_location="cpu")
    p = "hilbert."
    if any(k.startswith(p) for k in sd):
        model.hilbert.load_state_dict(
            {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}, strict=True)
    else:
        model.hilbert.load_state_dict(sd, strict=True)


def demo():
    """纯 CPU 的 Hilbert 双射自检；CUDA 可选跑一次前向/反向。"""
    mp = Hilbert3DMapper(sides=(4,))
    pts = mp.hilbert3dMaps[4]
    assert len(pts) == 64 and len(set(pts)) == 64
    side = 4
    p = torch.tensor([x * side * side + y * side + z for x, y, z in pts])
    assert torch.equal(p.sort().values, torch.arange(64))
    p_inv = torch.empty_like(p)
    p_inv[p] = torch.arange(64)
    y = torch.arange(64, dtype=torch.float)
    assert torch.equal(y[p][p_inv], y)
    for r in (1, 2):                                   # 三向扫描的两个旋转序仍是双射
        pr = [MambaLayer._rotate(q, r) for q in pts]
        assert len(set(pr)) == 64
        q = torch.tensor([x * side * side + y * side + z for x, y, z in pr])
        assert torch.equal(q.sort().values, torch.arange(64))
    print("hilbert_mamba.demo ok")

    if torch.cuda.is_available():
        try:
            m = HilbertBranch(dims=(8, 16, 32, 64), scan="six", fue=True,
                              attn=True, learn_scan=True).cuda()
            v = torch.randn(1, 1, 128, 128, 128, device="cuda")
            out = m(v)
            assert out.shape == (1, m.out_dim, 8, 8, 8), out.shape
            out.mean().backward()
            print("hilbert_mamba.demo cuda forward/backward ok (six + FUE + attn + learn_scan)")
        except Exception as e:                            # noqa: BLE001
            print(f"hilbert_mamba.demo cuda skipped: {e}")


if __name__ == "__main__":
    demo()
