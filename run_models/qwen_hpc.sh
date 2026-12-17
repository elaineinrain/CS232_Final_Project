#!/bin/bash
#SBATCH --job-name=qwen
#SBATCH --partition=day-long-gpu
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=qwen_%j.log
# Start a vLLM server on two A6000 cards and ask it the cases. Run qwen_setup.sh first, then:
#     sbatch qwen_hpc.sh          citations by name (47 recent and 50 pilot cases), and facts only (47 recent cases)
#     sbatch qwen_hpc.sh text     with the text of the shared citations (47 recent cases), needs data/llm_inputs_text.jsonl
#     sbatch qwen_hpc.sh old 1    the 50 pilot cases, facts only and with texts: cases 1, 3, 5, ... (results in old_1/)
#     sbatch qwen_hpc.sh old 2    cases 2, 4, 6, ... (results in old_2/), so that two jobs can share the work
#     sbatch qwen_hpc.sh high 1   the 47 recent cases with texts and the highest reasoning effort: cases 1, 3, 5, ... (results in high_1/)
#     sbatch qwen_hpc.sh high 2   cases 2, 4, 6, ... (results in high_2/)
#     sbatch qwen_hpc.sh high facts   the 47 recent cases with the highest reasoning effort, facts only (results in high_facts/)
#     sbatch qwen_hpc.sh high names   the same with the citations by name (results in high_names/)
# If the job stops, submit it again: answered cases are skipped.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
MODEL=Qwen/Qwen3.8-27B
REVISION=37561816e66b5b9153b1b64c10968c18c1e6f4a0
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export NCCL_P2P_DISABLE=1       # direct traffic between A6000 cards can hang on some servers
unset LD_LIBRARY_PATH PYTHONPATH
export PATH="$PWD/venv/bin:$PATH"

VERSION="${1:-names}"
PART="${2:-}"
if [ "$VERSION" = old ] || [ "$VERSION" = high ]; then
    case "$VERSION $PART" in
        "old 1"|"old 2") GROUP='"pilot": true'; EXPECTED=25 ;;
        "high 1"|"high 2") GROUP='"recent": true'; EXPECTED=$((25 - PART)) ;;
        "high facts"|"high names") GROUP='"recent": true'; EXPECTED=47 ;;
        *) echo "Use: sbatch qwen_hpc.sh old 1|2   or   sbatch qwen_hpc.sh high 1|2|facts|names"; exit 1 ;;
    esac
    DIR="${VERSION}_$PART"
    mkdir -p "$DIR/data"
    ln -sf "$PWD/run_llm.py" "$PWD/llm_prompt.py" "$DIR/"
    for f in llm_inputs.jsonl llm_inputs_text.jsonl; do     # every second case of the group for 1 and 2, otherwise all
        grep "$GROUP" "data/$f" | awk -v part="$PART" 'part !~ /^[12]$/ || NR % 2 == part % 2' > "$DIR/data/$f"
        N=$(wc -l < "$DIR/data/$f")
        if [ "$N" -ne "$EXPECTED" ]; then echo "data/$f gives $N cases instead of $EXPECTED. Upload the new file first"; exit 1; fi
    done
fi
# 32768 tokens hold the longest prompt without texts, and the answer. With texts the model needs its full length
# The highest effort can use 65536 tokens for the answer alone
if [ "$VERSION" = high ] && [ "$EXPECTED" = 47 ]; then LENGTH=81920; AT_ONCE=16
elif [ "$VERSION" = text ] || [ "$VERSION" = old ] || [ "$VERSION" = high ]; then LENGTH=262144; AT_ONCE=4; else LENGTH=32768; AT_ONCE=64; fi
# --language-model-only: the image part is not loaded
ARGS="--revision $REVISION --tensor-parallel-size 2 --max-model-len $LENGTH --gpu-memory-utilization 0.92
      --max-num-seqs $AT_ONCE --reasoning-parser qwen3 --language-model-only"
echo "$(date '+%T') starting vLLM on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
vllm serve "$MODEL" $ARGS --host 127.0.0.1 --port "$PORT" > "vllm_${SLURM_JOB_ID:-0}.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null' EXIT

for ((i = 0; i < 360; i++)); do         # up to one hour
    curl -sf -m 5 "http://127.0.0.1:$PORT/health" > /dev/null && break
    if ! kill -0 $SERVER 2>/dev/null; then
        echo "vLLM STOPPED. Last lines of its log:"; tail -40 "vllm_${SLURM_JOB_ID:-0}.log"; exit 1
    fi
    sleep 10
done
curl -sf -m 5 "http://127.0.0.1:$PORT/health" > /dev/null || { echo "vLLM was not ready after an hour"; exit 1; }
echo "$(date '+%T') vLLM is ready"

export QWEN_BASE_URL="http://127.0.0.1:$PORT/v1" QWEN_VERSION="$MODEL@${REVISION:0:8}"
export QWEN_SERVER="vllm $(python -c 'import importlib.metadata as m; print(m.version("vllm"))'), 2x A6000, $(echo $ARGS)"
PROBLEMS=0
if [ "$VERSION" = text ]; then
    python -u run_llm.py --model qwen --recent --input text --start 1 --most $AT_ONCE || PROBLEMS=1
elif [ "$VERSION" = old ]; then
    cd "$DIR"
    python -u run_llm.py --model qwen --input facts --start $AT_ONCE --most $AT_ONCE || PROBLEMS=1
    python -u run_llm.py --model qwen --input text --start 1 --most $AT_ONCE || PROBLEMS=1
elif [ "$VERSION" = high ]; then
    cd "$DIR"
    case "$PART" in facts|names) INPUT="$PART"; START=$AT_ONCE ;; *) INPUT=text; START=1 ;; esac
    python -u run_llm.py --model qwen --recent --input $INPUT --effort high --start $START --most $AT_ONCE || PROBLEMS=1
else
    python -u run_llm.py --model qwen --recent || PROBLEMS=1
    python -u run_llm.py --model qwen || PROBLEMS=1
    python -u run_llm.py --model qwen --recent --input facts || PROBLEMS=1
fi
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
if [ $PROBLEMS = 0 ]; then echo "$(date '+%T') ALL DONE"; else echo "$(date '+%T') FINISHED WITH PROBLEMS, see above"; exit 1; fi
