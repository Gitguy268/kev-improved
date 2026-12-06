#!/bin/sh
# Fetch the pinned Kev source (Apache-2.0) and the weights this pilot starts from.
set -eu
cd "$(dirname "$0")"
rev=556167b5b151152cb4101629e25d883e9ead5094
if [ ! -d upstream ]; then
    git clone https://github.com/jaredpalmer/kev upstream
    git -C upstream checkout --quiet "$rev"
fi
export HF_HOME="$PWD/model-cache"
hf download Qwen/Qwen3.5-0.8B-Base --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68
hf download jaredpalmer/kev-0.8b --revision 9a45d25eb2ab761841196625383fa1dff0e56c1e --local-dir baseline-checkpoint
