#!/bin/bash
# 用法: bash run_ssl.sh [其余 ssl.py 参数]
#   默认 = E3（v1.0）：SimMIM，Merlin + HilbertMamba 双分支，100 epoch
#   SimSiam 对照：bash run_ssl.sh --objective simsiam
#   O1（恢复 Hilbert 48/96/192/384）：
#     bash run_ssl.sh --objective simsiam --hilbert-dims 48,96,192,384
#   O6（O3 架构 + SimSiam 继续预训练）：
#     bash run_ssl.sh --objective simsiam --o3 \
#       --merlin-ckpt logs/20261208_235341/encoder_dual.pth
#   E3-H（Hilbert-only SimMIM）：ARCH=hilbert bash run_ssl.sh
#   E3-H-SS（Hilbert-only SimSiam）：ARCH=hilbert bash run_ssl.sh --objective simsiam
#   旧单分支：ARCH=merlin bash run_ssl.sh
#
# 每次启动：
#   logs/<YYYYmmdd_HHMMSS>/   ← encoder_dual.pth、log.csv
#   out.log                   ← 本次 stdout（覆盖上一次），终端 tail 实时看
# 产物给下游微调：
#   bash run_train.sh --grid merlin --fold N --arch dual --adabn --merlin-ckpt logs/<TS>/encoder_dual.pth
#
# 训练用 setsid nohup 后台跑；Ctrl-C 只停 tail，不停训练。

set -u
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/anaconda3/envs/mamba-merlin/bin/python}
ARCH=${ARCH:-dual}

TS=$(date +%Y%m%d_%H%M%S)
OUT=logs/$TS
mkdir -p "$OUT"

setsid nohup "$PY" -u -m valve_train.ssl --arch "$ARCH" "$@" --out "$OUT" > out.log 2>&1 < /dev/null &
PID=$!
echo "== ssl  $OUT  (pid $PID)"
echo "== log  $(pwd)/out.log   权重 $OUT"
echo "== Ctrl-C 只退出预览，训练继续；再看: tail -f out.log"
tail -f --pid="$PID" out.log
wait "$PID"
rc=$?
echo "== exit $rc -> $OUT"
exit $rc
