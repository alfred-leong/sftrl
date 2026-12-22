#!/usr/bin/env bash
# Rebuild the code and environments exactly as used: third-party repos at pinned commits with
# this repo's patches, and the two virtualenvs. Data and models are separate (see README.md).
#
#   ./setup.sh             # everything below, in order
#   ./setup.sh code        # clone verl, evalchemy, lm-evaluation-harness into third_party/ + patch
#   ./setup.sh verl        # verl env from verl's uv.lock (training, data scripts)
#   ./setup.sh evalchemy   # evalchemy env from requirements/evalchemy.txt (evaluation)
#
# Needs git and uv (https://docs.astral.sh/uv/). Env locations: ENV_ROOT (default ./envs),
# or set it in local.env (see local.env.example).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
source "$ROOT/scripts/models.sh"   # ENV_ROOT, VERL_ENV, EVALCHEMY_ENV (+ local.env)

# name | url | commit | patch
REPOS=(
    "verl|https://github.com/volcengine/verl.git|acad9875a8bdfc81afbcb0a50d146b2630f44093|patches/verl.patch"
    "evalchemy|https://github.com/mlfoundations/evalchemy.git|6ed674159b37f740f2353a86f596f49f6ac13c19|patches/evalchemy.patch"
    "lm-evaluation-harness|https://github.com/EtashGuha/lm-evaluation-harness.git|4071e1823bc1d05d1b394e03925b436a46de637e|patches/lm-evaluation-harness.patch"
)

setup_code() {
    mkdir -p "$ROOT/third_party"
    for entry in "${REPOS[@]}"; do
        IFS='|' read -r name url commit patch <<< "$entry"
        dir=$ROOT/third_party/$name
        if [ ! -d "$dir/.git" ]; then
            git clone --quiet "$url" "$dir"
        fi
        if [ "$(git -C "$dir" rev-parse HEAD)" != "$commit" ]; then
            git -C "$dir" diff --quiet || { echo "$dir has local changes; not switching commits" >&2; exit 1; }
            git -C "$dir" fetch --quiet origin "$commit" 2>/dev/null || git -C "$dir" fetch --quiet origin
            git -C "$dir" checkout --quiet "$commit"
        fi
        if git -C "$dir" apply --reverse --check "$ROOT/$patch" 2>/dev/null; then
            echo "$name: at ${commit:0:8}, patch already applied"
        else
            git -C "$dir" apply "$ROOT/$patch"
            echo "$name: at ${commit:0:8}, patch applied"
        fi
    done
}

setup_verl() {
    # Exact package set from verl's lockfile (torch 2.13 cu130, vLLM 0.29, transformers 5.12, ...).
    # The lockfile needs Python >= 3.12; pin the interpreter so uv does not pick another one.
    cd "$ROOT/third_party/verl"
    uv venv --python 3.12.3 "$VERL_ENV"
    UV_PROJECT_ENVIRONMENT=$VERL_ENV uv sync --frozen --all-packages --extra fsdp --extra vllm --extra math
    echo "verl env: $VERL_ENV"
}

setup_evalchemy() {
    # evalchemy needs Python 3.10 (one of its pins has no newer wheel).
    uv venv --python 3.10.19 "$EVALCHEMY_ENV"
    VIRTUAL_ENV=$EVALCHEMY_ENV uv pip install pip -r "$ROOT/requirements/evalchemy.txt"
    # The local packages go through pip: evalchemy's pyproject has a relative-path dependency
    # (fschat @ file:eval/chat_benchmarks/MTBench) that uv refuses and pip resolves from here.
    cd "$ROOT/third_party/evalchemy"
    "$EVALCHEMY_ENV/bin/python" -m pip install --no-deps \
        -e . -e ../lm-evaluation-harness ./eval/chat_benchmarks/MTBench
    echo "evalchemy env: $EVALCHEMY_ENV"
}

case "${1:-all}" in
    code) setup_code ;;
    verl) setup_verl ;;
    evalchemy) setup_evalchemy ;;
    all) setup_code; setup_verl; setup_evalchemy ;;
    *) echo "usage: $0 [code|verl|evalchemy|all]" >&2; exit 1 ;;
esac
