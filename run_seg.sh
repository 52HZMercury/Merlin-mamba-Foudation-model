#!/bin/bash
# 用法: bash run_seg.sh --target root|calc [其余 seg.py 参数]
#   注意: 后续分割只跑 root；calc 不再安排新实验（保留命令仅供复现历史结果）
#   默认 E4（v1.0）: 双分支编码器初始化
#   主动脉根: bash run_seg.sh --target root --adabn --merlin-ckpt logs/<TS>/encoder_dual.pth
#   钙化（历史复现）: bash run_seg.sh --target calc --adabn --merlin-ckpt logs/<TS>/encoder_dual.pth \
#               --patch 64,64,32 --w-bce 0.1 --sw --val-interval 20
#   O3:       bash run_seg.sh --target root --adabn --fusion multi --o3 \
#               --merlin-ckpt logs/20261208_235341/encoder_dual.pth
#   从零基线: ARCH=segresnet bash run_seg.sh --target root
#   小基线:   ARCH=basicunet|segresnet_plain|merlin_scratch|dual_scratch|hilbert
#             （unetr 固定整卷，只用于 root 整卷，不用于 calc patch）
#
# 每次启动：
#   logs/<YYYYmmdd_HHMMSS>/   ← best/last.pth、log.csv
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

setsid nohup "$PY" -u -m valve_train.seg --arch "$ARCH" "$@" --out "$OUT" > out.log 2>&1 < /dev/null &
PID=$!
echo "== seg  $OUT  (pid $PID)"
echo "== log  $(pwd)/out.log   权重 $OUT"
echo "== Ctrl-C 只退出预览，训练继续；再看: tail -f out.log"
tail -f --pid="$PID" out.log
wait "$PID"
rc=$?
echo "== exit $rc -> $OUT"
exit $rc
