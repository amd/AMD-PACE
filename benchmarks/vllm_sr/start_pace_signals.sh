#!/usr/bin/env bash
# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************
#
# Start the PACE side of a vLLM-SR deployment: one server per signal model on its
# own cores, an optional embedding balancer, and the rendered vLLM-SR config. The
# classifier signals serve vLLM-SR's http_classify contract on /classify directly:
# server mode via pace-server's own /classify route, plugin mode via the pace_vllm_sr
# endpoint plugin. Either way the router points straight at those servers.
#
#   MODELS_DIR=/models ./start_pace_signals.sh            # start
#   ./start_pace_signals.sh stop                           # stop
#
# Environment (defaults reproduce the 128-core reference layout in docs/vLLM-SR.md):
#   MODELS_DIR       required. Holds the signal model directories (see docs/vLLM-SR.md).
#   INTENT JAILBREAK PII EMBED  model directory names under MODELS_DIR; default to the
#                    reference mmbert32k signal models, override to serve your own
#   MODE             server (default) | plugin
#                      server : pace-server (serves /classify directly); fused encoder stack (PACE_FUSED_ENCODER=0 selects the PACE-ops path)
#                      plugin : vLLM with the pace-vllm + pace_vllm_sr plugins
#   DOMAIN_CORES     default 0-15       JAILBREAK_CORES  default 16-31      PII_CORES  default 32-63
#   EMBED_CORES      default "64-95 96-127"  one entry per embedding replica; two or more start the balancer
#   NUMA_NODE        default 0          memory node for every server
#   OUT_DIR          default ./vllm_sr_run   logs, pids and the rendered config (vllm-sr-pace.yaml)
#   PACE_SERVER      default pace-server     VLLM_BIN  default vllm     PYTHON  default python
#                   (the embedding balancer runs as `$PYTHON pace_embed_balancer.py`, so PYTHON needs amd-pace)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-$PWD/vllm_sr_run}"
mkdir -p "$OUT_DIR"

if [ "${1:-}" = "stop" ]; then
  if [ -f "$OUT_DIR/pids" ]; then
    while read -r pid; do kill -- "-$pid" 2>/dev/null || true; done < "$OUT_DIR/pids"
    rm -f "$OUT_DIR/pids"
  fi
  echo "stopped"
  exit 0
fi

: "${MODELS_DIR:?set MODELS_DIR to the directory holding the signal models}"
MODE="${MODE:-server}"
DOMAIN_CORES="${DOMAIN_CORES:-0-15}"
JAILBREAK_CORES="${JAILBREAK_CORES:-16-31}"
PII_CORES="${PII_CORES:-32-63}"
EMBED_CORES="${EMBED_CORES:-64-95 96-127}"
NUMA_NODE="${NUMA_NODE:-0}"
PACE_SERVER="${PACE_SERVER:-pace-server}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PYTHON="${PYTHON:-python}"

INTENT="${INTENT:-mmbert32k-intent-classifier-merged}"
JAILBREAK="${JAILBREAK:-mmbert32k-jailbreak-detector-merged}"
PII="${PII:-mmbert32k-pii-detector-merged}"
EMBED="${EMBED:-mmbert-embed-32k-2d-matryoshka}"
for m in $INTENT $JAILBREAK $PII $EMBED; do
  [ -d "$MODELS_DIR/$m" ] || { echo "missing model directory: $MODELS_DIR/$m" >&2; exit 1; }
done

: > "$OUT_DIR/pids"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# launch_model <name> <cores> <index> <plugins>: serving port is 8610+index.
# server mode serves vLLM-SR's /classify directly (SR-only; the contract is taken
# from the model). <plugins> sets VLLM_PLUGINS in plugin mode and is ignored in server mode.
launch_model() {
  local name=$1 cores=$2 idx=$3 plugins=$4 port=$((8610 + $3))
  if [ "$MODE" = "server" ]; then
    setsid nohup "$PACE_SERVER" --numa_physcpubind "$cores" --numa_membind "$NUMA_NODE" --omp_wait_policy passive \
      --server_model "$MODELS_DIR/$name" --server_host 127.0.0.1 --server_port $((8600 + idx)) \
      --router_host 127.0.0.1 --router_port "$port" --dtype bfloat16 --encoder_pack \
      > "$OUT_DIR/$name-$idx.log" 2>&1 &
  else
    VLLM_PLUGINS="$plugins" VLLM_CPU_OMP_THREADS_BIND="$cores" VLLM_CPU_KVCACHE_SPACE=4 \
      setsid nohup numactl --physcpubind="$cores" --membind="$NUMA_NODE" "$VLLM_BIN" serve "$MODELS_DIR/$name" \
      --runner pooling --host 127.0.0.1 --port "$port" --dtype bfloat16 --max-model-len 512 \
      --served-model-name "$name" > "$OUT_DIR/$name-$idx.log" 2>&1 &
  fi
  echo $! >> "$OUT_DIR/pids"
}

wait_healthy() {
  local port=$1 path=/v1/health
  [ "$MODE" = "plugin" ] && path=/health
  for _ in $(seq 1 150); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port$path")" = 200 ] && return 0
    sleep 2
  done
  echo "server on port $port did not become healthy; see $OUT_DIR" >&2
  exit 1
}

launch_model "$INTENT" "$DOMAIN_CORES" 0 pace,pace_vllm_sr
launch_model "$JAILBREAK" "$JAILBREAK_CORES" 1 pace,pace_vllm_sr
launch_model "$PII" "$PII_CORES" 2 pace,pace_vllm_sr
idx=3; embed_ports=()
for cores in $EMBED_CORES; do
  launch_model "$EMBED" "$cores" "$idx" pace
  embed_ports+=($((8610 + idx)))
  idx=$((idx + 1))
done
for p in 8610 8611 8612 "${embed_ports[@]}"; do wait_healthy "$p"; done

# Both modes serve the classifier contract on the model's own port (8610-8612):
# server mode via pace-server's own /classify route, plugin mode via the
# pace_vllm_sr plugin. The health check above already waited on these ports.
INTENT_PORT=8610 JAILBREAK_PORT=8611 PII_PORT=8612
wait_ports=()

EMBED_PORT=${embed_ports[0]}
if [ "${#embed_ports[@]}" -gt 1 ]; then
  EMBED_PORT=8620
  setsid nohup "$PYTHON" "$HERE/pace_embed_balancer.py" "$EMBED_PORT" "${embed_ports[@]}" > "$OUT_DIR/embed-balancer.log" 2>&1 &
  echo $! >> "$OUT_DIR/pids"
  wait_ports+=("$EMBED_PORT")
fi

sed -e "s#@MODELS_DIR@#$MODELS_DIR#g" -e "s#@EMBED_PORT@#$EMBED_PORT#g" \
    -e "s#@INTENT@#$INTENT#g" -e "s#@JAILBREAK@#$JAILBREAK#g" \
    -e "s#@PII@#$PII#g" -e "s#@EMBED@#$EMBED#g" \
    -e "s#@INTENT_PORT@#$INTENT_PORT#g" -e "s#@JAILBREAK_PORT@#$JAILBREAK_PORT#g" \
    -e "s#@PII_PORT@#$PII_PORT#g" \
    "$HERE/vllm-sr-pace.yaml.in" > "$OUT_DIR/vllm-sr-pace.yaml"

# the balancer imports PACE (and torch) on start, so wait until it accepts connections
if ((${#wait_ports[@]})); then
  for p in "${wait_ports[@]}"; do
    ready=0
    for _ in $(seq 1 60); do
      (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null && { ready=1; break; }
      sleep 1
    done
    [ "$ready" = 1 ] || { echo "service on port $p did not become ready; see $OUT_DIR" >&2; exit 1; }
  done
fi
echo "PACE signal servers are up (MODE=$MODE). vLLM-SR config: $OUT_DIR/vllm-sr-pace.yaml"
