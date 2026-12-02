#!/usr/bin/env bash
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH
D=$HOME/GEN-AI/tp1-v250/k124-v240-pf
CORPUS=$HOME/GEN-AI/qwen3.8-flash-next-dgx-spark-tp-2/results/corpus-code.txt
COLD=$HOME/GEN-AI/backlog/k81/cold.py
K81AN=$HOME/GEN-AI/backlog/k123/k81an.py
cleanup() {
  sparkrun stop "$D/prof.yaml" --hosts <dgx-01> >> "$D/job.log" 2>&1 || true
  docker ps -q --filter name=sparkrun | xargs -r docker rm -f >> "$D/job.log" 2>&1 || true
}
trap cleanup EXIT
echo "[$(date)] starting prof.yaml" > "$D/job.log"
sparkrun run "$D/prof.yaml" --hosts <dgx-01> --solo --no-follow >> "$D/job.log" 2>&1
for i in $(seq 1 120); do
  code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/health || true)
  [ "$code" = "200" ] && break
  sleep 5
done
c=$(docker ps --format "{{.Names}}" | grep sparkrun | head -1)
docker exec "$c" cat /tmp/sparkrun_serve.log > "$D/serve.log" 2>&1 || true
[ "$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/health || true)" = "200" ] || { echo "BOOT FAILED"; exit 1; }
echo "[$(date)] healthy; running warmup + 3x 16K + profile" >> "$D/job.log"
python3 "$COLD" run --base http://127.0.0.1:8000 --corpus "$CORPUS" --lens 2048 --reps 1 --seed v240w --cskip 0 --out "$D/cold-warm.json" >> "$D/job.log" 2>&1
python3 "$COLD" run --base http://127.0.0.1:8000 --corpus "$CORPUS" --lens 16384 --reps 1 --seed v240w16 --cskip 10000 --out "$D/cold-w16.json" >> "$D/job.log" 2>&1
python3 "$COLD" run --base http://127.0.0.1:8000 --corpus "$CORPUS" --lens 16384 --reps 3 --seed v240ttft --cskip 80000 --out "$D/cold-ttft.json" > "$D/cold-ttft.txt" 2>&1
curl -s -m 60 -X POST http://127.0.0.1:8000/start_profile > "$D/start.txt" 2>&1
python3 "$COLD" run --base http://127.0.0.1:8000 --corpus "$CORPUS" --lens 16384 --reps 1 --seed v240prof --cskip 300000 --out "$D/cold-prof.json" > "$D/cold-prof.txt" 2>&1
curl -s -m 900 -X POST http://127.0.0.1:8000/stop_profile > "$D/stop.txt" 2>&1
sleep 20
docker exec "$c" sh -c "cd /cache/runtime && tar -cz prof-1x-v240-pf && rm -rf prof-1x-v240-pf" > "$D/trace.tgz"
mkdir -p "$D/trace" && tar -xzf "$D/trace.tgz" -C "$D/trace" && rm -f "$D/trace.tgz"
tf=$(find "$D/trace" -name "*.pt.trace.json*" | head -1)
echo "TRACE_FILE=$tf" >> "$D/job.log"
python3 "$K81AN" trace "$tf" > "$D/k81an.txt" 2>&1
echo "[$(date)] DONE" >> "$D/job.log"
