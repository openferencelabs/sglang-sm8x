#!/bin/bash
set -x
export SGLANG_BUILD_RUST_EXTS=none
source /workspace/sglang/env/bin/activate
cd /workspace/sglang/src
uv pip install -e python --torch-backend=auto
python -c 'import torch,sglang;print("TORCH",torch.__version__,torch.version.cuda,torch.cuda.is_available(),sglang.__version__)'
echo INSTALL_DONE
