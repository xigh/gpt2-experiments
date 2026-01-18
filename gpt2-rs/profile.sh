#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: ./profile.sh [timeprofiler|dtrace] --model <path> --prompt <text> [--max-tokens N] [--xpath <expr>]
       ./profile.sh summarize --input <timeprofiler.xml> [--out <base>] [--top N] [--include-stacks]

Examples:
  ./profile.sh timeprofiler --model ./rust-models/gpt2 --prompt "Hello" --max-tokens 50
  ./profile.sh dtrace --model ./rust-models/gpt2 --prompt "Hello" --max-tokens 50
  ./profile.sh timeprofiler --model ./rust-models/gpt2 --prompt "Hello" --xpath '/trace-toc/run[@number=\"1\"]/data/table[@schema=\"time-profile\"]'
  ./profile.sh summarize --input timeprofiler.xml --out timeprofiler_summary --top 30
USAGE
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

MODE="$1"
shift

if [[ "$MODE" == "summarize" ]]; then
  INPUT=""
  OUT_BASE="timeprofiler_summary"
  TOP_N="30"
  INCLUDE_STACKS="0"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --input)
        INPUT="$2"
        shift 2
        ;;
      --out)
        OUT_BASE="$2"
        shift 2
        ;;
      --top)
        TOP_N="$2"
        shift 2
        ;;
      --include-stacks)
        INCLUDE_STACKS="1"
        shift 1
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        echo "Unknown arg: $1" >&2
        usage
        exit 1
        ;;
    esac
  done

  if [[ -z "$INPUT" ]]; then
    echo "Missing --input" >&2
    usage
    exit 1
  fi

  python3 - <<'PY' "$INPUT" "$OUT_BASE" "$TOP_N" "$INCLUDE_STACKS"
import csv
import sys
import xml.etree.ElementTree as ET

input_path, out_base, top_n_str, include_stacks_str = sys.argv[1:5]
top_n = int(top_n_str)
include_stacks = include_stacks_str == "1"

tree = ET.parse(input_path)
root = tree.getroot()

binary_map = {}
for binary in root.iter("binary"):
    bid = binary.attrib.get("id")
    name = binary.attrib.get("name")
    if bid and name:
        binary_map[bid] = name

def frame_binary_name(frame):
    binary = frame.find("binary")
    if binary is None:
        return None
    name = binary.attrib.get("name")
    if name:
        return name
    ref = binary.attrib.get("ref")
    if ref:
        return binary_map.get(ref)
    return None

counts_leaf = {}
counts_leaf_gpt = {}
counts_stack = {}
total = 0

for row in root.iter("row"):
    backtrace = row.find("backtrace")
    if backtrace is None:
        continue
    frames = backtrace.findall("frame")
    if not frames:
        continue

    total += 1
    leaf = frames[0].attrib.get("name", "<unknown>")
    counts_leaf[leaf] = counts_leaf.get(leaf, 0) + 1

    gpt_name = None
    for frame in frames:
        if frame_binary_name(frame) == "gpt2-rs":
            gpt_name = frame.attrib.get("name", "<unknown>")
            break
    if gpt_name:
        counts_leaf_gpt[gpt_name] = counts_leaf_gpt.get(gpt_name, 0) + 1

    if include_stacks:
        stack = ";".join(f.attrib.get("name", "<unknown>") for f in frames)
        counts_stack[stack] = counts_stack.get(stack, 0) + 1

def top_items(d):
    return sorted(d.items(), key=lambda kv: kv[1], reverse=True)[:top_n]

md_path = f"{out_base}.md"
csv_path = f"{out_base}.csv"

with open(md_path, "w", encoding="utf-8") as md:
    md.write("# Time Profiler Summary\n\n")
    md.write(f"- samples: {total}\n")
    md.write(f"- top_n: {top_n}\n\n")

    md.write("## Top leaf frames (all binaries)\n\n")
    md.write("| function | samples | percent |\n|---|---:|---:|\n")
    for name, count in top_items(counts_leaf):
        pct = (count / total * 100.0) if total else 0.0
        md.write(f"| `{name}` | {count} | {pct:.2f}% |\n")
    md.write("\n")

    md.write("## Top leaf frames (gpt2-rs only)\n\n")
    md.write("| function | samples | percent |\n|---|---:|---:|\n")
    for name, count in top_items(counts_leaf_gpt):
        pct = (count / total * 100.0) if total else 0.0
        md.write(f"| `{name}` | {count} | {pct:.2f}% |\n")
    md.write("\n")

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["type", "function", "samples", "percent"])
    for name, count in top_items(counts_leaf):
        pct = (count / total * 100.0) if total else 0.0
        w.writerow(["leaf", name, count, f"{pct:.4f}"])
    for name, count in top_items(counts_leaf_gpt):
        pct = (count / total * 100.0) if total else 0.0
        w.writerow(["leaf_gpt", name, count, f"{pct:.4f}"])

if include_stacks:
    stacks_path = f"{out_base}.stacks.csv"
    with open(stacks_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stack", "samples", "percent"])
        for stack, count in sorted(counts_stack.items(), key=lambda kv: kv[1], reverse=True):
            pct = (count / total * 100.0) if total else 0.0
            w.writerow([stack, count, f"{pct:.4f}"])

print(f"Wrote {md_path}")
print(f"Wrote {csv_path}")
if include_stacks:
    print(f"Wrote {stacks_path}")
PY
  exit 0
fi

MODEL=""
PROMPT=""
MAX_TOKENS="50"
XPATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="$2"
      shift 2
      ;;
    --prompt)
      PROMPT="$2"
      shift 2
      ;;
    --max-tokens)
      MAX_TOKENS="$2"
      shift 2
      ;;
    --xpath)
      XPATH="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$MODEL" || -z "$PROMPT" ]]; then
  echo "Missing --model or --prompt" >&2
  usage
  exit 1
fi

BIN="target/release/gpt2-rs"
if [[ ! -x "$BIN" ]]; then
  echo "Building release binary..." >&2
  cargo build --release
fi

case "$MODE" in
  timeprofiler)
    TRACE_OUT="gpt2.trace"
    TOC_OUT="timeprofiler.toc.xml"
    EXPORT_OUT="timeprofiler.xml"

    echo "Recording Time Profiler trace -> $TRACE_OUT" >&2
    sudo xctrace record --template "Time Profiler" \
      --output "$TRACE_OUT" \
      --launch -- "$BIN" --model "$MODEL" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS"

    echo "Fixing ownership on trace (root -> current user)..." >&2
    sudo chown -R "$USER" "$TRACE_OUT"

    echo "Exporting TOC -> $TOC_OUT" >&2
    xctrace export --input "$TRACE_OUT" --toc --output "$TOC_OUT"

    if [[ -n "$XPATH" ]]; then
      echo "Exporting XPath -> $EXPORT_OUT" >&2
      xctrace export --input "$TRACE_OUT" --xpath "$XPATH" --output "$EXPORT_OUT"
      echo "Done: $EXPORT_OUT" >&2
    else
      echo "Done: $TOC_OUT (choose a table XPath, then re-run with --xpath)" >&2
    fi
    ;;
  dtrace)
    OUT="stacks.txt"
    CMD=("$BIN" "--model" "$MODEL" "--prompt" "$PROMPT" "--max-tokens" "$MAX_TOKENS")
    CMD_ESCAPED="$(printf '%q ' "${CMD[@]}")"
    echo "Recording DTrace stacks -> $OUT" >&2
    sudo dtrace -x ustackframes=100 -n '
profile-997 /pid == $target/ { @[ustack()] = count(); }' \
      -c "$CMD_ESCAPED" \
      -o "$OUT"
    echo "Done: $OUT" >&2
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    usage
    exit 1
    ;;
esac
