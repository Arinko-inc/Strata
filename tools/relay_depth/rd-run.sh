#!/bin/bash
# rd-run.sh TAG EXE [ENV=VAL ...]: llmsv04 (RX 7800 XT) alone - a relay worker (~/b/svc-7800-base.sh's arguments and
# flags, on 127.0.0.1:7851), its next worker a stage_sink_dfr (127.0.0.1:7852; SINK_ARGS, e.g. "--delay-ms 12 --depth 4"),
# its main process a stage_probe_dfr (DFR_ARGS, e.g. "--windows 64 --pipe 4").  STRATA_RELAY_WIN_DEPTH's check.
# Layers [LB, LE) = [14, 23) by default (the parent's 4-stage runs' relay A: all in VRAM; the base script's [18, 30)
# does not fit 16 GiB whole and its windows time out).
# ENV=VAL: the worker's extra environment; NAME= (empty) unsets one of the base script's.
# Only while ~/b/gpu-window is there (the parent's mark).  The token stays in the base script (a 0700 copy is made
# in $L and removed at the end; nothing here prints it).
L=~/wt/relay-depth-logs; mkdir -p $L
T=~/wt/relay-depth
tag=$1; exe=$2; shift 2
W=/home/arinko/b/gpu-window
[ -f $W ] || { echo "no gpu-window"; exit 3; }
pgrep -f "stage-worker 7851" >/dev/null && { echo "another worker on 7851"; exit 4; }
B=~/b/svc-7800-base.sh
eval "$(grep -o 'STRATA_STAGE_TOKEN=[^ ]*' $B | head -1 | sed 's/^/export /')"
S=$L/.run-$tag.sh
umask 077
{
  grep -v '^exec \|^  --' $B
  for kv in "$@"; do
    case "$kv" in *=) echo "unset ${kv%=}";; *) echo "export $kv";; esac
  done
  sed -n '/^exec /,$p' $B | sed -e "s#^exec [^ ]*#exec $exe#" -e 's/--stage-worker [0-9]*/--stage-worker 7851/' \
    -e 's/--stage-next [^ ]*/--stage-next 127.0.0.1:7852/' -e 's/--stage-bind [^ ]*/--stage-bind 127.0.0.1/' \
    -e "s/--stage-begin [0-9]* --stage-end [0-9]*/--stage-begin ${LB:-14} --stage-end ${LE:-23}/"
} > $S
chmod 700 $S
vram() { for f in /sys/class/drm/card*/device/mem_info_vram_used; do [ -r $f ] && echo -n "$(( $(cat $f) / 1048576 ))/$(( $(cat ${f%_used}_total) / 1048576 )) MiB "; done; }
cap=${CAP:-420}
timeout $cap $T/stage_sink_dfr 7852 --chunk 3072 $SINK_ARGS > $L/sink-$tag.log 2>&1 &
SPID=$!
echo "$(date +%T) $tag: VRAM before the worker: $(vram)"
timeout $cap $S > $L/worker-$tag.log 2>&1 &
WPID=$!
trap 'kill $WPID $SPID 2>/dev/null; sleep 1; for p in $(pgrep -f "stage-worker 7851"); do kill $p 2>/dev/null; done; for i in $(seq 1 40); do pgrep -f "stage-worker 7851" >/dev/null || break; sleep 1; done; pkill -f "stage_sink_dfr 7852" 2>/dev/null; rm -f $S; wait 2>/dev/null' EXIT
for i in $(seq 1 $cap); do
  grep -q "listening on 127.0.0.1:7851" $L/worker-$tag.log && break
  kill -0 $WPID 2>/dev/null || { echo "$tag: the worker exited"; tail -5 $L/worker-$tag.log | grep -v TOKEN; exit 1; }
  [ -f $W ] || { echo "$tag: the gpu-window closed"; exit 3; }
  sleep 1
done
echo "$(date +%T) $tag: listening after $i s; VRAM $(vram)"
echo "== dfr $DFR_ARGS (sink: $SINK_ARGS; worker: $*)" > $L/probe-$tag.log
timeout ${DFR_TIMEOUT:-240} $T/stage_probe_dfr 127.0.0.1:7851 $DFR_ARGS >> $L/probe-$tag.log 2>&1; echo "$(date +%T) $tag: dfr exit $?; VRAM $(vram)"
kill -0 $WPID 2>/dev/null && echo "$tag: the worker is still up" || echo "$tag: THE WORKER EXITED"
grep -h "^==\|PASS\|FAIL\|all passed\|^  [a-z0-9-]* *all \|kStageBatchDeferred\|stage_probe" $L/probe-$tag.log | cut -c1-230
grep -h "RELAY_WIN_DEPTH\|WK_PIPED_MTP\|deferred batch windows: own\|never committed\|not read\|100% VRAM\|out of VRAM\|out of memory\|rror" $L/worker-$tag.log | grep -v TOKEN | cut -c1-420 | tail -${WLINES:-8}
echo "sink: $(grep -c 'sink: run' $L/sink-$tag.log) runs ($(grep -c 'flags=2' $L/sink-$tag.log) deferred), $(grep -c 'sink: dcommit' $L/sink-$tag.log) deferred commits; late windows out as one came: $(grep -o 'out=[0-9]*' $L/sink-$tag.log | sort | uniq -c | tr '\n' ' ')"
