#!/bin/bash
# 用法: bash run_train.sh --grid merlin --fold 0 [其余 train.py 参数]
#   E3（v1.0，默认）: 双分支初始化
#     bash run_train.sh --grid merlin --fold 0 --adabn \
#       --merlin-ckpt logs/<TS>/encoder_dual.pth
#   E0 从零:  ARCH=segresnet bash run_train.sh --grid merlin --fold 0
#   E2 单分支: ARCH=merlin bash run_train.sh --grid merlin --fold 0 --adabn
#   基线/架构对照: ARCH=basicunet|segresnet_plain|unetr|merlin_scratch|dual_scratch|hilbert
#   O1 下游: 加 --hilbert-dims 48,96,192,384（配合 O1 的 encoder_dual.pth）
#   O2a: --fusion multi --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth
#   O2b: --fusion multi --hilbert-dims 48,96,192,384 --merlin-ckpt logs/20261210_210608/encoder_dual.pth
#   O3:  --o3 --fusion multi --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth
#   O4a: --o4 --fusion multi --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth
#        （--o4 已隐含 O3 的三向扫描 + FUE；attention 零初始化，起点与 O3 相同）
#   O4b: PY=$HOME/anaconda3/envs/mamba-merlin2/bin/python bash run_train.sh ... --o4-mamba2
#        （O3 + Mamba2，不加 attention；新块随机初始化，只加载 downsample/GSC/MLP）
#   O5:  --o5 --fusion multi --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth
#        （O3 + 六向 Hilbert 扫描 + 可学习扫描权重）
#   R4:  --r4 --fusion multi --hilbert-dims 16,32,64,128 --merlin-ckpt logs/20261208_235341/encoder_dual.pth
#        （O3 + 固定 120mm 瓣膜 ROI 裁剪后再走 Hilbert）
#     （unetr 固定整卷 224×224×160）
#
# 每次启动：
#   logs/<YYYYmmdd_HHMMSS>/   ← 权重 best/last.pth、log.csv、TensorBoard
#   out.log                   ← 本次 stdout（覆盖上一次），终端 tail 实时看
#
# 训练用 setsid nohup 后台跑；Ctrl-C 只停 tail，不停训练。

set -u
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/anaconda3/envs/mamba-merlin/bin/python}
ARCH=${ARCH:-dual}

TS=$(date +%Y%m%d_%H%M%S)
OUT=logs/$TS
mkdir -p "$OUT"

setsid nohup "$PY" -u -m valve_train.train --arch "$ARCH" "$@" --out "$OUT" > out.log 2>&1 < /dev/null &
PID=$!
echo "== run  $OUT  (pid $PID)"
echo "== log  $(pwd)/out.log   权重 $OUT"
echo "== Ctrl-C 只退出预览，训练继续；再看: tail -f out.log"
tail -f --pid="$PID" out.log
wait "$PID"
rc=$?
echo "== exit $rc -> $OUT"
exit $rc
