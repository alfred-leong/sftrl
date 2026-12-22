#!/usr/bin/env bash
# Turn a training checkpoint into a standalone HF model (for evalchemy and as the GRPO start).
#
#   scripts/merge.sh sft  <model> <step>                 -> checkpoints/sft/<model>/hf/global_step_<step>
#   scripts/merge.sh grpo <model> <sft_step|base> <step> -> checkpoints/grpo/<model>/<sft_step|base>/hf/global_step_<step>
#   scripts/merge.sh opd  <model> <sft_step|base> <step> -> checkpoints/opd/<model>/<sft_step|base>/hf/global_step_<step>
#   scripts/merge.sh grpo_deepmath <model> <sft_step|base> <step>  (as grpo, under checkpoints/grpo_deepmath)
#   scripts/merge.sh grpo_deepmath_dapo <model> <sft_step|base> <step>  (as grpo, under checkpoints/grpo_deepmath_dapo)
#
# sft: exports the full fine-tuning checkpoint (scripts/export_sft.py).
# grpo, grpo_deepmath, grpo_deepmath_dapo, opd: merge the LoRA adapter into the model the run started from (scripts/merge_lora.py).
# Both write the training chat template's tokenizer and generation_config.
set -euo pipefail
source "$(dirname "$0")/models.sh"

STAGE=${1:?usage: $0 sft <model> <step> | $0 grpo|grpo_deepmath|grpo_deepmath_dapo|opd <model> <sft_step|base> <step>}
MODEL=${2:?missing model}
resolve_model "$MODEL"
export PATH=$VERL_ENV/bin:$PATH
cd "$VERL_DIR"
case "$STAGE" in
    sft)
        STEP=${3:?missing step}
        CUDA_VISIBLE_DEVICES= "$VERL_ENV/bin/python" "$RUN_ROOT/scripts/export_sft.py" \
            --ckpt "$CKPT_ROOT/sft/$MODEL/global_step_$STEP" \
            --template "$TEMPLATE_PATH" \
            --out "$CKPT_ROOT/sft/$MODEL/hf/global_step_$STEP" ;;
    grpo|grpo_deepmath|grpo_deepmath_dapo*|grpo_dapo17k*|opd)
        INIT=${3:?missing sft_step|base}
        STEP=${4:?missing step}
        if [ "$INIT" = base ]; then BASE=$MODEL_PATH; else BASE=$CKPT_ROOT/sft/$MODEL/hf/global_step_$INIT; fi
        CUDA_VISIBLE_DEVICES= "$VERL_ENV/bin/python" "$RUN_ROOT/scripts/merge_lora.py" \
            --ckpt "$CKPT_ROOT/$STAGE/$MODEL/$INIT/global_step_$STEP/actor" \
            --base "$BASE" \
            --template "$TEMPLATE_PATH" \
            --out "$CKPT_ROOT/$STAGE/$MODEL/$INIT/hf/global_step_$STEP" ;;
    *) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
