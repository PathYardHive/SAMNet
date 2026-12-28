#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install 'torch==2.1.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'dgl==2.1.0' 'torchdata==0.7.0' -f https://data.dgl.ai/wheels/repo.html
python -m pip install -r requirements-tested.txt
python -c 'import torch,dgl; print("PyTorch",torch.__version__,"DGL",dgl.__version__)'
python examples/synthetic_demo.py
