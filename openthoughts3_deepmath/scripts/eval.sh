#!/usr/bin/env bash
# Evaluate a model with evalchemy (the harness OpenThoughts reports with) on vLLM.
#
#   GPUS=0,1 scripts/eval.sh <hf_model_dir | model name> [tasks]
#
#   <hf_model_dir>  a merged checkpoint (scripts/merge.sh output)
#   <model name>    an untrained registry model, evaluated with the chat template it is trained
#                   with (the instruct sibling's tokenizer for base models)
#   tasks           default AIME24,AIME25,AMC23,MATH500,GPQADiamond,LiveCodeBenchv5 (evalchemy
#                   task names). Others available without extra setup: HMMT, JEEBench, MMLUPro,
#                   CodeElo (scores on the statement's sample tests only).
#
# evalchemy's settings for these tasks: the model's chat template, temperature 0.7, up to
# 32768 new tokens; AIME24, AIME25 and AMC23 average 10 samples per problem, MATH500 one,
# GPQADiamond (198 multiple-choice science questions) and LiveCodeBenchv5 (369 contest problems)
# 3. LiveCodeBenchv5 runs the generated programs against hidden tests on this machine, in
# subprocesses with evalchemy's reliability guard, using all CPU cores. Each GPU runs one vLLM
# replica (data parallel).
#
# max_model_len (MAX_MODEL_LEN) is 32768 for every model, so results are comparable: prompt plus
# output stop at 32768 tokens. It is the smallest context among the models (Qwen3-*-Base, their
# checkpoints, Qwen2.5-7B-Instruct); going past a model's max_position_embeddings crashes vLLM
# (positions beyond the RoPE cache).
#
# Results: eval_results/<name>/, one folder per evaluated model (EVAL_NAME overrides <name>):
#   checkpoints/sft/<model>/hf/global_step_<N>               -> <model>-sft-step<N>
#   checkpoints/grpo/<model>/<sft_step>/hf/global_step_<N>   -> <model>-sft<sft_step>-grpo-step<N>
#   checkpoints/grpo/<model>/base/hf/global_step_<N>         -> <model>-base-grpo-step<N>
#   (opd, grpo_deepmath and grpo_deepmath_dapo as grpo), an untrained <model name> -> <model name>
#   any other directory                                       -> its basename
set -euo pipefail
source "$(dirname "$0")/models.sh"

TARGET=${1:?usage: GPUS=.. $0 <hf_model_dir | model name> [tasks]}
TASKS=${2:-AIME24,AIME25,AMC23,MATH500,GPQADiamond,LiveCodeBenchv5}
GPUS=${GPUS:?set GPUS, e.g. GPUS=0,1}
NGPU=$(gpu_count "$GPUS")

if [ -d "$TARGET" ]; then
    MODEL_DIR=$(cd "$TARGET" && pwd)
    if [[ $MODEL_DIR =~ /sft/([^/]+)/hf/global_step_([0-9]+)$ ]]; then
        NAME=${BASH_REMATCH[1]}-sft-step${BASH_REMATCH[2]}
    elif [[ $MODEL_DIR =~ /(grpo|grpo_deepmath|grpo_deepmath_dapo[^/]*|grpo_dapo17k[^/]*|opd)/([^/]+)/([^/]+)/hf/global_step_([0-9]+)$ ]]; then
        INIT=${BASH_REMATCH[3]}
        [ "$INIT" = base ] || INIT=sft$INIT
        NAME=${BASH_REMATCH[2]}-$INIT-${BASH_REMATCH[1]}-step${BASH_REMATCH[4]}
    else
        NAME=$(basename "$MODEL_DIR")
    fi
    OUT=$RUN_ROOT/eval_results/${EVAL_NAME:-$NAME}
else
    # Untrained model: a view of its weights with the training tokenizer/chat template.
    resolve_model "$TARGET"
    MODEL_DIR=$RUN_ROOT/eval_results/$TARGET/model_view
    OUT=$RUN_ROOT/eval_results/${EVAL_NAME:-$TARGET}
    make_model_view "$MODEL_DIR"
fi
mkdir -p "$OUT"

export CUDA_VISIBLE_DEVICES=$GPUS
export PATH=$EVALCHEMY_ENV/bin:$PATH   # ninja etc. for vLLM/flashinfer kernel builds
cd "$EVALCHEMY_DIR"
"$EVALCHEMY_ENV/bin/python" -m eval.eval \
    --model vllm \
    --tasks "$TASKS" \
    --model_args "pretrained=$MODEL_DIR,tensor_parallel_size=1,data_parallel_size=$NGPU,dtype=bfloat16,gpu_memory_utilization=${GPU_MEM:-0.9},max_model_len=${MAX_MODEL_LEN:-32768}" \
    --batch_size auto \
    --apply_chat_template True \
    --output_path "$OUT" \
    "${@:3}"
