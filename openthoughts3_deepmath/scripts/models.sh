# Model registry, sourced by the launch scripts.
#
#   resolve_model <name>   sets MODEL_PATH     weights under models/
#                               TEMPLATE_PATH  tokenizer + chat template to train and evaluate
#                                              with: the instruct sibling for base models
#
# Names are the folder names under models/base_pretrained_models and models/base_finetuned_models.

RUN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PRETRAINED=$RUN_ROOT/models/base_pretrained_models
FINETUNED=$RUN_ROOT/models/base_finetuned_models
CKPT_ROOT=${CKPT_ROOT:-$RUN_ROOT/checkpoints}   # override for scratch runs

resolve_model() {
    case "$1" in
        Qwen3-4B-Base)          MODEL_PATH=$PRETRAINED/$1; TEMPLATE_PATH=$FINETUNED/Qwen3-4B ;;
        Qwen3-8B-Base)          MODEL_PATH=$PRETRAINED/$1; TEMPLATE_PATH=$FINETUNED/Qwen3-8B ;;
        Qwen2.5-7B)             MODEL_PATH=$PRETRAINED/$1; TEMPLATE_PATH=$FINETUNED/Qwen2.5-7B-Instruct ;;
        Llama-3.1-8B)           MODEL_PATH=$PRETRAINED/$1; TEMPLATE_PATH=$FINETUNED/Llama-3.1-8B-Instruct ;;
        Qwen3-4B|Qwen3-8B|Qwen2.5-7B-Instruct|Llama-3.1-8B-Instruct)
                                MODEL_PATH=$FINETUNED/$1;  TEMPLATE_PATH=$FINETUNED/$1 ;;
        *) echo "unknown model '$1'; expected one of: Qwen3-4B Qwen3-4B-Base Qwen3-8B Qwen3-8B-Base" \
                "Qwen2.5-7B-Instruct Qwen2.5-7B Llama-3.1-8B-Instruct Llama-3.1-8B" >&2; return 1 ;;
    esac
}

# Machine-specific settings (ENV_ROOT, RAY_TMPDIR, caches) go in local.env, which is not tracked.
if [ -f "$RUN_ROOT/local.env" ]; then source "$RUN_ROOT/local.env"; fi

# Environments created by setup.sh.
ENV_ROOT=${ENV_ROOT:-$RUN_ROOT/envs}
VERL_DIR=$RUN_ROOT/third_party/verl
VERL_ENV=${VERL_ENV:-$ENV_ROOT/verl}
EVALCHEMY_DIR=$RUN_ROOT/third_party/evalchemy
EVALCHEMY_ENV=${EVALCHEMY_ENV:-$ENV_ROOT/evalchemy}
if [ -n "${RAY_TMPDIR:-}" ]; then export RAY_TMPDIR; mkdir -p "$RAY_TMPDIR"; fi
# Two verl runs on one host each start a Ray cluster whose first job id is 01000000, and verl names
# its trainer-to-vLLM weight-sync sockets /tmp/rl-colocate-zmq-<job id>-...: tag them with this
# launch's pid so concurrent runs do not bind the same sockets (third_party/verl reads the tag).
export VERL_ZMQ_RUN_TAG=${VERL_ZMQ_RUN_TAG:-pid$$-}

gpu_count() { echo "$1" | tr ',' '\n' | grep -c .; }

# make_model_view <dir>: the resolved model's weights (symlinks) with TEMPLATE_PATH's tokenizer,
# chat template and generation_config (stop tokens), for running an untrained model in the
# chat format it is trained with. Call resolve_model first.
make_model_view() {
    local dir=$1
    [ -d "$dir" ] && return 0
    mkdir -p "$dir"
    ln -s "$MODEL_PATH"/*.safetensors "$MODEL_PATH"/config.json "$dir"/
    if [ -e "$MODEL_PATH/model.safetensors.index.json" ]; then
        ln -s "$MODEL_PATH/model.safetensors.index.json" "$dir"/
    fi
    for f in tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json \
             chat_template.jinja vocab.json merges.txt; do
        if [ -e "$TEMPLATE_PATH/$f" ]; then cp "$TEMPLATE_PATH/$f" "$dir"/; fi
    done
}
