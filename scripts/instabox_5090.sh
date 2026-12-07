#!/usr/bin/env bash
# Cost-frugal workflow wrapper for running and benchmarking loopy on an RTX 5090 via instabox.
# Keep --auto-suspend and --delete-after short so idle GPU minutes are not wasted.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BOX="${LOOPY_BOX:-loopy-5090}"
GPU="${LOOPY_GPU:-rtx5090}"
SNAPSHOT="${LOOPY_SNAPSHOT:-}"
TEMPLATE="${LOOPY_TEMPLATE:-gpu-metal}"
AUTO_SUSPEND="${LOOPY_AUTO_SUSPEND:-5m}"
DELETE_AFTER="${LOOPY_DELETE_AFTER:-2h}"
QUEUE_TIMEOUT="${LOOPY_QUEUE_TIMEOUT:-30m}"
REMOTE_REPO="${LOOPY_REMOTE_REPO:-loopy}"
REMOTE_LLAMA_DIR="${LOOPY_REMOTE_LLAMA_DIR:-llama.cpp}"

AUTO_STOP=0
POSITIONAL=()
for arg in "$@"; do
    case "$arg" in
        --auto-stop)
            AUTO_STOP=1
            ;;
        *)
            POSITIONAL+=("$arg")
            ;;
    esac
done
set -- "${POSITIONAL[@]}"

CMD="${1:-help}"
if [[ $# -gt 0 ]]; then
    shift
fi

cleanup_box() {
    if [[ "$AUTO_STOP" -eq 1 ]]; then
        echo "[instabox_5090] Auto-stopping $BOX..." >&2
        instabox stop "$BOX" >/dev/null 2>&1 || true
    fi
}
trap cleanup_box EXIT

require_instabox() {
    if ! command -v instabox >/dev/null 2>&1; then
        echo "ERROR: instabox CLI not found in PATH." >&2
        exit 1
    fi
}

cmd_check() {
    require_instabox
    echo "Checking instabox installation and login state..."
    if instabox whoami; then
        echo "instabox CLI is authenticated."
        instabox ls || true
    else
        echo "instabox is not authenticated or API check failed. Run: instabox login" >&2
        return 1
    fi
}

cmd_up() {
    require_instabox
    if instabox get "$BOX" >/dev/null 2>&1; then
        echo "Box $BOX already exists; starting..."
        instabox start "$BOX" --queue --queue-timeout "$QUEUE_TIMEOUT"
    else
        echo "Creating $BOX (--gpu $GPU --auto-suspend $AUTO_SUSPEND --delete-after $DELETE_AFTER)..."
        local args=(
            create
            --name "$BOX"
            --gpu "$GPU"
            --queue
            --queue-timeout "$QUEUE_TIMEOUT"
            --auto-suspend "$AUTO_SUSPEND"
            --delete-after "$DELETE_AFTER"
        )
        if [[ -n "$SNAPSHOT" ]]; then
            args+=(--snapshot "$SNAPSHOT")
        elif [[ -n "$TEMPLATE" ]]; then
            args+=(--template "$TEMPLATE")
        fi
        instabox "${args[@]}"
    fi
    instabox exec "$BOX" -- nvidia-smi
}

cmd_sync() {
    require_instabox
    local tmp_list tmp_tar
    tmp_list="$(mktemp "${TMPDIR:-/tmp}/loopy-files.XXXXXX")"
    tmp_tar="$(mktemp "${TMPDIR:-/tmp}/loopy-src.XXXXXX.tar.gz")"
    trap 'rm -f "$tmp_list" "$tmp_tar"; cleanup_box' EXIT

    (
        cd "$REPO_ROOT"
        git ls-files -co --exclude-standard | grep -vE '^(target/|bench/results/|bench/__pycache__/|.*\.pyc$|.*\.gguf$|.*\.loopy-pack$)' >"$tmp_list"
        if [[ -f "bench/results/llama_baseline.json" ]]; then
            echo "bench/results/llama_baseline.json" >>"$tmp_list"
        fi
        tar -czf "$tmp_tar" -T "$tmp_list"
    )
    instabox push "$BOX" "$tmp_tar" /tmp/loopy_src.tar.gz
    instabox exec "$BOX" -- bash -lc "mkdir -p \"\$HOME/$REMOTE_REPO\" && tar -xzf /tmp/loopy_src.tar.gz -C \"\$HOME/$REMOTE_REPO\" && rm -f /tmp/loopy_src.tar.gz"
    rm -f "$tmp_list" "$tmp_tar"
    trap cleanup_box EXIT
    echo "Synced repo to $BOX:\$HOME/$REMOTE_REPO"
}

cmd_setup() {
    require_instabox
    local remote_script
    remote_script="$(mktemp "${TMPDIR:-/tmp}/loopy-setup.XXXXXX.sh")"
    cat >"$remote_script" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH"

nvidia-smi
command -v nvcc >/dev/null 2>&1 && nvcc --version || { echo "ERROR: nvcc not found"; exit 1; }

if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
    export PATH="\$HOME/.cargo/bin:\$PATH"
fi
rustc --version
cargo --version

if ! command -v cmake >/dev/null 2>&1; then
    if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
        sudo apt-get update -qq && sudo apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    else
        apt-get update -qq && apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    fi
fi

LLAMA_DIR="\$HOME/$REMOTE_LLAMA_DIR"
if [[ ! -d "\$LLAMA_DIR" ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "\$LLAMA_DIR"
fi
if [[ ! -x "\$LLAMA_DIR/build/bin/llama-bench" ]] || [[ ! -x "\$LLAMA_DIR/build/bin/llama-server" ]]; then
    cmake -S "\$LLAMA_DIR" -B "\$LLAMA_DIR/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="120"
    cmake --build "\$LLAMA_DIR/build" --target llama-bench llama-server llama-tokenize -j"\$(nproc)"
fi

cd "\$HOME/$REMOTE_REPO"
LOOPY_SKIP_Q2=1 bash bench/download_models.sh
EOF
    instabox push "$BOX" "$remote_script" /tmp/loopy_setup.sh
    rm -f "$remote_script"
    instabox exec "$BOX" --timeout 600 -- bash -lc "chmod +x /tmp/loopy_setup.sh && /tmp/loopy_setup.sh && rm -f /tmp/loopy_setup.sh"
}

cmd_test() {
    require_instabox
    local extra_flags=()
    local real_suite=0
    for arg in "$@"; do
        if [[ "$arg" == "--real" ]]; then
            real_suite=1
        else
            extra_flags+=("$arg")
        fi
    done

    local extra_quoted=""
    if [[ ${#extra_flags[@]} -gt 0 ]]; then
        printf -v extra_quoted '%q ' "${extra_flags[@]}"
    fi

    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        cd \"\$HOME/$REMOTE_REPO\"
        cargo test --workspace -- --test-threads=1 ${extra_quoted}
    "
    if [[ "$real_suite" -eq 1 ]]; then
        instabox exec "$BOX" --timeout 600 -- bash -lc "
            set -euo pipefail
            export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
            cd \"\$HOME/$REMOTE_REPO\"
            cargo test --release -p loopy-engine --test cuda_engine_tests -- --ignored --nocapture test_real_gemma4_26b_cuda_5090_suite
        "
    fi
}

cmd_bench() {
    require_instabox
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        export LLAMA_BIN_DIR=\"\$HOME/$REMOTE_LLAMA_DIR/build/bin\"
        cd \"\$HOME/$REMOTE_REPO\"
        cargo build --release -p loopy-cli
        ./target/release/loopy inspect \"\$HOME/.cache/loopy/models/gemma-4-26B_q4_0-it.gguf\"
        python3 bench/compare.py \
            --skip-build \
            --rounds 3 \
            --specs off,suffix,mtp,auto \
            --llama-modes none,ngram-simple,draft-mtp \
            --batch-sizes 8,16 \
            --skip-q2 \
            --out-md bench/results/comparison_5090.md \
            --out-json bench/results/comparison_5090.json \
            ${extra_quoted}
    "
}

cmd_ollama() {
    require_instabox
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.local/bin:\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        export LLAMA_BIN_DIR=\"\$HOME/$REMOTE_LLAMA_DIR/build/bin\"
        if ! command -v ollama >/dev/null 2>&1; then
            echo 'Installing ollama...' >&2
            if ! command -v zstd >/dev/null 2>&1; then
                if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                    sudo apt-get update -qq && sudo apt-get install -y -qq zstd
                else
                    apt-get update -qq && apt-get install -y -qq zstd
                fi
            fi
            if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                curl -fsSL https://ollama.com/install.sh | sudo sh
            else
                curl -fsSL https://ollama.com/install.sh | sh
            fi
        fi
        ollama --version
        cd \"\$HOME/$REMOTE_REPO\"
        python3 bench/bench_ollama.py \
            --rounds 2 \
            --sections single \
            --out-json bench/results/ollama_5090.json \
            --comparison-json bench/results/comparison_5090.json \
            ${extra_quoted}
    "
}

cmd_setup_qwen4() {
    require_instabox
    local remote_script
    remote_script="$(mktemp "${TMPDIR:-/tmp}/loopy-setup-qwen4.XXXXXX")"
    cat >"$remote_script" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH"

LLAMA_DIR="\$HOME/$REMOTE_LLAMA_DIR"
if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
    if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
        sudo apt-get update -qq && sudo apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    else
        apt-get update -qq && apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    fi
fi
if [[ ! -d "\$LLAMA_DIR" ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "\$LLAMA_DIR"
fi
if [[ ! -f "\$LLAMA_DIR/src/models/qwen4exp.cpp" ]]; then
    echo "Updating llama.cpp to pull qwen4exp support..." >&2
    git -C "\$LLAMA_DIR" fetch --depth 1 origin master
    git -C "\$LLAMA_DIR" reset --hard FETCH_HEAD
    cmake -S "\$LLAMA_DIR" -B "\$LLAMA_DIR/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="120"
    cmake --build "\$LLAMA_DIR/build" --target llama-bench llama-server llama-tokenize -j"\$(nproc)"
else
    echo "llama.cpp already has qwen4exp.cpp; checking binaries..." >&2
    if [[ ! -x "\$LLAMA_DIR/build/bin/llama-bench" ]] || [[ ! -x "\$LLAMA_DIR/build/bin/llama-server" ]] || [[ ! -x "\$LLAMA_DIR/build/bin/llama-tokenize" ]]; then
        cmake -S "\$LLAMA_DIR" -B "\$LLAMA_DIR/build" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DGGML_CUDA=ON \
            -DCMAKE_CUDA_ARCHITECTURES="120"
        cmake --build "\$LLAMA_DIR/build" --target llama-bench llama-server llama-tokenize -j"\$(nproc)"
    fi
fi

df -h "\$HOME" "\$HOME/.cache" || true
cd "\$HOME/$REMOTE_REPO"
bash bench/download_qwen4.sh
EOF
    instabox push "$BOX" "$remote_script" /tmp/loopy_setup_qwen4.sh
    rm -f "$remote_script"
    instabox exec "$BOX" --timeout 600 -- bash -lc "chmod +x /tmp/loopy_setup_qwen4.sh && /tmp/loopy_setup_qwen4.sh && rm -f /tmp/loopy_setup_qwen4.sh"
}

cmd_test_qwen4() {
    require_instabox
    local extra_flags=()
    local real_suite=0
    for arg in "$@"; do
        if [[ "$arg" == "--real" ]]; then
            real_suite=1
        else
            extra_flags+=("$arg")
        fi
    done

    local extra_quoted=""
    if [[ ${#extra_flags[@]} -gt 0 ]]; then
        printf -v extra_quoted '%q ' "${extra_flags[@]}"
    fi

    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        cd \"\$HOME/$REMOTE_REPO\"
        cargo test --workspace -- --test-threads=1 ${extra_quoted}
    "
    if [[ "$real_suite" -eq 1 ]]; then
        instabox exec "$BOX" --timeout 600 -- bash -lc "
            set -euo pipefail
            export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
            cd \"\$HOME/$REMOTE_REPO\"
            cargo test --release -p loopy-engine --test qwen4_cuda_tests -- --ignored --nocapture test_real_qwen4_35b_cuda_5090_suite
        "
    fi
}

cmd_bench_qwen4() {
    require_instabox
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    # The full comparison runs longer than instabox exec's 600 s cap, so it runs detached on
    # the box and this side polls the log until it finishes.
    local log="/tmp/loopy_bench_qwen4.log"
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        cd \"\$HOME/$REMOTE_REPO\"
        cargo build --release -p loopy-cli
        QWEN4_MODEL=\"\$HOME/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf\"
        ./target/release/loopy inspect \"\$QWEN4_MODEL\"
        cat >/tmp/loopy_bench_qwen4.sh <<'INNER'
#!/usr/bin/env bash
export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
export LLAMA_BIN_DIR=\"\$HOME/$REMOTE_LLAMA_DIR/build/bin\"
cd \"\$HOME/$REMOTE_REPO\"
# llama.cpp gathers token embeddings from the memory-mapped GGUF on the host. On a 24 GB box
# a cold page cache adds up to 40% run-to-run noise to its prefill, so warm it first.
cat \"\$HOME/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf\" >/dev/null
python3 bench/compare.py \\
    --model \"\$HOME/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf\" \\
    --prompts-json bench/prompts_qwen4.json \\
    --builtin-mtp --skip-build --rounds 5 \\
    --precision-reference bench/results/qwen4_f32_reference.json \\
    --specs off,suffix,mtp,auto \\
    --llama-modes none,ngram-simple,draft-mtp \\
    --batch-sizes 8,16 --skip-q2 \\
    --out-md bench/results/comparison_qwen4_5090.md \\
    --out-json bench/results/comparison_qwen4_5090.json \\
    ${extra_quoted}
echo \"BENCH_EXIT \$?\"
INNER
        setsid nohup bash /tmp/loopy_bench_qwen4.sh >$log 2>&1 </dev/null &
    "
    echo "Benchmark running on $BOX; log at $log"
    until instabox exec "$BOX" -- bash -lc "grep -q BENCH_EXIT $log" >/dev/null 2>&1; do
        sleep 60
    done
    instabox exec "$BOX" -- bash -lc "tail -n 40 $log"
}

cmd_ollama_qwen4() {
    require_instabox
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    # The full Ollama run (per-prompt suite, prefill, MTP and 8/16 concurrent users, 5 rounds)
    # runs longer than instabox exec's 600 s cap, so it runs detached on the box and this
    # side polls the log until it finishes, like bench-qwen4.
    local log="/tmp/loopy_ollama_qwen4.log"
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        if ! command -v ollama >/dev/null 2>&1; then
            echo 'Installing ollama...' >&2
            if ! command -v zstd >/dev/null 2>&1; then
                if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                    sudo apt-get update -qq && sudo apt-get install -y -qq zstd
                else
                    apt-get update -qq && apt-get install -y -qq zstd
                fi
            fi
            if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                curl -fsSL https://ollama.com/install.sh | sudo sh
            else
                curl -fsSL https://ollama.com/install.sh | sh
            fi
        fi
        # The installer enables a systemd service that would hold the GPU between runs.
        # The bench starts its own private ollama serve, so keep the service off.
        if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files ollama.service >/dev/null 2>&1; then
            if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                sudo systemctl disable --now ollama >/dev/null 2>&1 || true
            else
                systemctl disable --now ollama >/dev/null 2>&1 || true
            fi
        fi
        ollama --version
        cat >/tmp/loopy_ollama_qwen4.sh <<'INNER'
#!/usr/bin/env bash
export PATH=\"\$HOME/.local/bin:\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
export LLAMA_BIN_DIR=\"\$HOME/$REMOTE_LLAMA_DIR/build/bin\"
cd \"\$HOME/$REMOTE_REPO\"
python3 bench/bench_ollama.py \\
    --model \"\$HOME/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf\" \\
    --model-name loopy-qwen4-35b-q4km \\
    --prompts-json bench/prompts_qwen4.json \\
    --comparison-json bench/results/comparison_qwen4_5090.json \\
    --out-json bench/results/ollama_qwen4_5090.json \\
    --rounds 5 \\
    --sections single,prefill,mtp,batch \\
    --batch-sizes 8,16 \\
    --batch-ctx-size 8192 \\
    --mtp-draft-n 3 \\
    --cleanup-model \\
    ${extra_quoted}
echo \"BENCH_EXIT \$?\"
INNER
        setsid nohup bash /tmp/loopy_ollama_qwen4.sh >$log 2>&1 </dev/null &
    "
    echo "Ollama benchmark running on $BOX; log at $log"
    until instabox exec "$BOX" -- bash -lc "grep -q BENCH_EXIT $log" >/dev/null 2>&1; do
        sleep 60
    done
    instabox exec "$BOX" -- bash -lc "tail -n 60 $log"
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/ollama_qwen4_5090.json" "$REPO_ROOT/bench/results/ollama_qwen4_5090.json"
}

cmd_pull() {
    require_instabox
    mkdir -p "$REPO_ROOT/bench/results"
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/comparison_5090.md" "$REPO_ROOT/bench/results/comparison_5090.md" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/comparison_5090.json" "$REPO_ROOT/bench/results/comparison_5090.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/ollama_5090.json" "$REPO_ROOT/bench/results/ollama_5090.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/comparison_qwen4_5090.md" "$REPO_ROOT/bench/results/comparison_qwen4_5090.md" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/comparison_qwen4_5090.json" "$REPO_ROOT/bench/results/comparison_qwen4_5090.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/ollama_qwen4_5090.json" "$REPO_ROOT/bench/results/ollama_qwen4_5090.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/llama_baseline.json" "$REPO_ROOT/bench/results/llama_baseline.json" || true
}

cmd_stop() {
    require_instabox
    instabox stop "$BOX"
}

cmd_rm() {
    require_instabox
    instabox rm "$BOX" --yes
}

cmd_dashboard() {
    exec python3 "$SCRIPT_DIR/dashboard.py" "$@"
}

case "$CMD" in
    check) cmd_check "$@" ;;
    up) cmd_up "$@" ;;
    sync) cmd_sync "$@" ;;
    setup) cmd_setup "$@" ;;
    setup-qwen4) cmd_setup_qwen4 "$@" ;;
    test) cmd_test "$@" ;;
    test-qwen4) cmd_test_qwen4 "$@" ;;
    bench) cmd_bench "$@" ;;
    bench-qwen4) cmd_bench_qwen4 "$@" ;;
    ollama) cmd_ollama "$@" ;;
    ollama-qwen4) cmd_ollama_qwen4 "$@" ;;
    pull) cmd_pull "$@" ;;
    stop) cmd_stop "$@" ;;
    rm) cmd_rm "$@" ;;
    dashboard) cmd_dashboard "$@" ;;
    *)
        echo "Usage: $0 [--auto-stop] {check|up|sync|setup|setup-qwen4|test [--real]|test-qwen4 [--real]|bench|bench-qwen4|ollama|ollama-qwen4|pull|stop|rm|dashboard}" >&2
        exit 1
        ;;
esac
