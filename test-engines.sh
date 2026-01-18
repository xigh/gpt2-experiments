#!/bin/bash
# Test GPT-2 implementations with available models
# Supports both Python and Rust implementations

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$SCRIPT_DIR/models/openai-community"
PYTHON="$SCRIPT_DIR/.venv/bin/python3"

# Check venv exists
if [[ ! -x "$PYTHON" ]]; then
    echo "Warning: Python venv not found at $PYTHON"
    echo "Python engines will be skipped."
    echo "Create it with: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
    PYTHON=""
fi

# Default test parameters
PROMPT="Once upon a time"
MAX_TOKENS=20

# Available Python engines
PYTHON_ENGINES=(
    "numpy-gpt2"
    "numpy-gpt2-kvcache"
    "pytorch-gpt2"
    "pytorch-gpt2-kvcache"
    "transformers-gpt2"
)

# Available Rust engines
RUST_ENGINES=(
    "gpt2-rs-naive"
    "gpt2-rs-threads-rayon"
    "gpt2-rs-threads-crossbeam"
    "gpt2-rs-threads-crossbeam-scope"
    "gpt2-rs-async-tokio"
)

# All engines
ENGINES=("${PYTHON_ENGINES[@]}" "${RUST_ENGINES[@]}")

# Detect available models
detect_models() {
    local models=()
    for model in gpt2 gpt2-medium gpt2-large gpt2-xl; do
        if [[ -f "$MODELS_DIR/$model/model.safetensors" ]]; then
            models+=("openai-community/$model")
        fi
    done
    echo "${models[@]}"
}

# Check if engine is Rust
is_rust_engine() {
    local engine="$1"
    for rust_engine in "${RUST_ENGINES[@]}"; do
        if [[ "$engine" == "$rust_engine" ]]; then
            return 0
        fi
    done
    return 1
}

# Build Rust engine if needed
build_rust_engine() {
    local engine="$1"
    local engine_dir="$SCRIPT_DIR/$engine"
    local binary="$engine_dir/target/release/$engine"

    if [[ ! -x "$binary" ]]; then
        echo "  Building $engine..."
        cd "$engine_dir"
        cargo build --release --quiet 2>/dev/null || {
            echo "  [FAIL] Build failed for $engine"
            return 1
        }
    fi
    return 0
}

# Run a single test and extract metrics
run_test() {
    local engine="$1"
    local model="$2"
    local engine_dir="$SCRIPT_DIR/$engine"

    if [[ ! -d "$engine_dir" ]]; then
        echo "  [SKIP] Engine not found: $engine"
        return 1
    fi

    cd "$engine_dir"

    local output

    if is_rust_engine "$engine"; then
        # Rust engine
        build_rust_engine "$engine" || return 1

        local binary="$engine_dir/target/release/$engine"
        local model_path="$MODELS_DIR/$(basename "$model")"

        output=$("$binary" --model "$model_path" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" --profile 2>&1)
    else
        # Python engine
        if [[ -z "$PYTHON" ]]; then
            echo "  [SKIP] Python not available: $engine"
            return 1
        fi

        if [[ "$engine" == "transformers-gpt2" ]]; then
            output=$($PYTHON main.py "$PROMPT" --model "$model" --max-new-tokens "$MAX_TOKENS" --profile 2>&1)
        else
            output=$($PYTHON main.py "$PROMPT" --model "$model" --profile 2>&1)
        fi
    fi

    # Extract metrics
    local memory=$(echo "$output" | grep -E "(NumPy array memory|Parameter memory)" | sed 's/.*: //')
    local ttft=$(echo "$output" | grep "TTFT:" | sed 's/.*: //')
    local tps=$(echo "$output" | grep "Tokens/s" | sed 's/.*: //' | cut -d'/' -f1 | xargs)

    # Print formatted result
    printf "  %-30s | %-12s | %-10s | %s\n" "$engine" "$memory" "$ttft" "$tps toks/s"

    return 0
}

# Run benchmark with table output
run_benchmark() {
    local model="$1"

    echo ""
    echo "Model: $model"
    echo "Prompt: \"$PROMPT\""
    echo ""
    printf "  %-30s | %-12s | %-10s | %s\n" "ENGINE" "MEMORY" "TTFT" "SPEED"
    printf "  %-30s-+-%-12s-+-%-10s-+-%s\n" "------------------------------" "------------" "----------" "------------"

    for engine in "${ENGINES[@]}"; do
        if [[ -d "$SCRIPT_DIR/$engine" ]]; then
            run_test "$engine" "$model" || true
        fi
    done
    echo ""
}

# Show usage
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -e, --engine ENGINE    Test specific engine"
    echo "  -m, --model MODEL      Test specific model (e.g., openai-community/gpt2)"
    echo "  -p, --prompt TEXT      Custom prompt (default: '$PROMPT')"
    echo "  -t, --tokens N         Max tokens to generate (default: $MAX_TOKENS)"
    echo "  -l, --list             List available engines and models"
    echo "  -a, --all              Test all model sizes"
    echo "  -h, --help             Show this help"
    echo ""
    echo "Examples:"
    echo "  $0 --list"
    echo "  $0 -e pytorch-gpt2-kvcache -m openai-community/gpt2"
    echo "  $0 --all"
}

# List available engines and models
list_available() {
    echo "=== Python Engines ==="
    for engine in "${PYTHON_ENGINES[@]}"; do
        if [[ -d "$SCRIPT_DIR/$engine" ]]; then
            echo "  [OK]   $engine"
        else
            echo "  [--]   $engine (not found)"
        fi
    done
    echo ""
    echo "=== Rust Engines ==="
    for engine in "${RUST_ENGINES[@]}"; do
        if [[ -d "$SCRIPT_DIR/$engine" ]]; then
            local binary="$SCRIPT_DIR/$engine/target/release/$engine"
            if [[ -x "$binary" ]]; then
                echo "  [OK]   $engine (built)"
            else
                echo "  [OK]   $engine (not built)"
            fi
        else
            echo "  [--]   $engine (not found)"
        fi
    done
    echo ""
    echo "=== Available Models ==="
    for model in gpt2 gpt2-medium gpt2-large gpt2-xl; do
        if [[ -f "$MODELS_DIR/$model/model.safetensors" ]]; then
            local size=$(du -h "$MODELS_DIR/$model/model.safetensors" | cut -f1)
            echo "  [OK]   openai-community/$model ($size)"
        else
            echo "  [--]   openai-community/$model (not downloaded)"
        fi
    done
}

# Parse arguments
SELECTED_ENGINE=""
SELECTED_MODEL=""
RUN_ALL=false
LIST_ONLY=false

while [[ $# -gt 0 ]]; do
    case $1 in
        -e|--engine)
            SELECTED_ENGINE="$2"
            shift 2
            ;;
        -m|--model)
            SELECTED_MODEL="$2"
            shift 2
            ;;
        -p|--prompt)
            PROMPT="$2"
            shift 2
            ;;
        -t|--tokens)
            MAX_TOKENS="$2"
            shift 2
            ;;
        -l|--list)
            LIST_ONLY=true
            shift
            ;;
        -a|--all)
            RUN_ALL=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

# Main
echo "=== GPT-2 Engine Benchmark ==="

if $LIST_ONLY; then
    echo ""
    list_available
    exit 0
fi

AVAILABLE_MODELS=($(detect_models))

if [[ ${#AVAILABLE_MODELS[@]} -eq 0 ]]; then
    echo "Error: No models found in $MODELS_DIR"
    echo "Run ./download-models.sh first"
    exit 1
fi

if $RUN_ALL; then
    for model in "${AVAILABLE_MODELS[@]}"; do
        run_benchmark "$model"
    done
elif [[ -n "$SELECTED_MODEL" ]]; then
    run_benchmark "$SELECTED_MODEL"
else
    run_benchmark "${AVAILABLE_MODELS[0]}"
fi

echo "=== Done ==="
