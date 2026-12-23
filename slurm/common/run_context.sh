#!/usr/bin/env bash
# Source from the repository root after Slurm has allocated resources.

s2s_run_begin() {
    : "${SLURM_JOB_ID:?Run within a Slurm allocation}"
    S2S_RUN_DIR=$(python3 src/s2s_finetuning/run_record.py start) || return
    export S2S_RUN_DIR
    printf 'Run directory: %s\n' "$S2S_RUN_DIR"
    exec >>"$S2S_RUN_DIR/slurm.log" 2>&1
    echo "Run directory: $S2S_RUN_DIR"
    trap 's2s_run_finish "$?"' EXIT
    trap 'exit 143' TERM
    trap 'exit 130' INT
}

s2s_gpu_monitor_start() {
    nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu,power.draw \
        --format=csv --loop-ms=1000 >"$S2S_RUN_DIR/metrics/gpu-samples.csv" \
        2>"$S2S_RUN_DIR/metrics/gpu-monitor.err" &
    S2S_MONITOR_PID=$!
}

s2s_run_finish() {
    local code=$1
    trap - EXIT
    if [[ -n "${S2S_MONITOR_PID:-}" ]]; then
        kill "$S2S_MONITOR_PID" 2>/dev/null || true
        wait "$S2S_MONITOR_PID" 2>/dev/null || true
    fi
    python3 src/s2s_finetuning/run_record.py finish "$S2S_RUN_DIR" "$code" || true
    exit "$code"
}
