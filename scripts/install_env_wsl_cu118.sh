#!/usr/bin/env bash
# =============================================================================
#  SAMNet K-ablation: create a CUDA 11.8 environment on WSL2 or Ubuntu.
#  torch 2.1.0+cu118 (Linux wheel) + dgl 2.1.0+cu118 (Linux wheel)
#
#  Usage: bash install_env_wsl_cu118.sh
#
#  WSL2 uses the Windows host GPU driver through /usr/lib/wsl/lib/libcuda.so.
#  The script leaves NVIDIA Linux drivers and the CUDA Toolkit untouched.
#  The CUDA runtime in the PyTorch cu118 wheel is sufficient for this experiment.
#  If the conda environment already exists, the script installs CUDA builds of
#  PyTorch and DGL into it, replacing any existing CPU builds.
# =============================================================================
set -euo pipefail

ENV_NAME="${ENV_NAME:-scST}"
TORCH_VER="2.1.0+cu118"
DGL_VER="2.1.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu118"
DGL_INDEX="https://data.dgl.ai/wheels/cu118/repo.html"

echo "============================================================"
echo " SAMNet K-ablation | WSL2 CUDA 11.8 环境"
echo "============================================================"

# ---------------------------------------------------------------- conda
if ! command -v conda >/dev/null 2>&1; then
  for p in "$HOME/miniconda3/etc/profile.d/conda.sh" \
           "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/opt/conda/etc/profile.d/conda.sh"; do
    if [ -f "$p" ]; then . "$p"; break; fi
  done
fi
if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] 未找到 conda。请先在 WSL Ubuntu 内安装 Miniconda："
  echo "  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh"
  echo "  bash ~/miniconda.sh -b -p \$HOME/miniconda3"
  echo "  . \$HOME/miniconda3/etc/profile.d/conda.sh"
  echo "然后重新运行本脚本。"
  exit 1
fi
echo "[OK] conda: $(command -v conda)"

# ---------------------------------------------------------------- GPU passthrough
echo
echo "[0/5] WSL2 GPU 直通检查"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi | head -10 || true
elif [ -x /usr/lib/wsl/lib/nvidia-smi ]; then
  /usr/lib/wsl/lib/nvidia-smi | head -10 || true
else
  echo "[WARN] nvidia-smi 不可用；仍继续安装，但请确认 Windows 主机驱动与 WSL 内核已更新"
fi
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

# ---------------------------------------------------------------- Environment
echo
echo "[1/5] conda 环境 $ENV_NAME (python 3.10)"
if conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
  echo "      环境已存在，复用（将覆盖安装 CUDA 版 torch/DGL）"
else
  conda create -n "$ENV_NAME" python=3.10 -y
fi
PIP="conda run -n $ENV_NAME python -m pip"

# ---------------------------------------------------------------- torch
echo
echo "[2/5] torch $TORCH_VER  (Linux cu118 wheel)"
$PIP install --upgrade pip setuptools wheel
$PIP install "torch==$TORCH_VER" --index-url "$TORCH_INDEX"

# ---------------------------------------------------------------- dgl
echo
echo "[3/5] dgl $DGL_VER  (Linux cu118 wheel)"
if ! $PIP install "dgl==$DGL_VER" -f "$DGL_INDEX"; then
  echo "[WARN] pip wheel 失败，改用 DGL conda channel ..."
  conda install -n "$ENV_NAME" -c dglteam/label/cu118 dgl -y
fi

# ---------------------------------------------------------------- Other dependencies
echo
echo "[4/5] 锁定其余依赖（对齐本机版本）"
$PIP install \
    "numpy==1.26.4" "pandas==2.0.3" "scikit-learn==1.7.2" "scipy==1.10.0" \
    "scanpy==1.11.5" "anndata==0.11.4" "h5py==3.16.0" "psutil==7.2.2" \
    "torchdata==0.7.0" pyyaml pydantic

# ---------------------------------------------------------------- Verification
echo
echo "[5/5] 验证：torch.cuda 必须为 True，且 DGL 图必须能放到 cuda:0"
conda run -n "$ENV_NAME" python -c "
import torch, dgl
print('torch              :', torch.__version__, '| built CUDA:', torch.version.cuda)
print('dgl                :', dgl.__version__)
print('torch.cuda available:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'torch 看不到 GPU —— 检查 Windows 驱动 / wsl --update'
assert (torch.version.cuda or '').startswith('11.8'), 'torch 不是 cu118 构建，可能被覆盖成 CPU 版'
g = dgl.graph(([0, 1], [1, 0]))
g = g.to('cuda')
print('DGL graph on cuda  :', g.device)
print('[ENV OK] 环境就绪')
"

echo
echo "============================================================"
echo " 环境就绪。下一步（在 SAMNet 仓库根目录）:"
echo "   conda activate $ENV_NAME"
echo "   python scripts/verify_release.py"
echo "   python samnet/ablations/run_k_ablation.py --datasets Skin --ks 4 8 12 16 24 --dry-run"
echo "============================================================"
echo
echo "若上一步 DGL graph .to('cuda') 失败，多半是装成了 CPU 版 DGL，执行："
echo "   conda run -n $ENV_NAME python -m pip uninstall -y dgl"
echo "   conda run -n $ENV_NAME python -m pip install dgl==$DGL_VER --no-deps -f $DGL_INDEX"
echo
echo "若报 'libcuda.so.1: cannot open shared object file'，在 WSL 里执行："
echo "   export LD_LIBRARY_PATH=/usr/lib/wsl/lib:\$LD_LIBRARY_PATH"
echo "   （并确认从未在 WSL 里 apt 装过 nvidia-driver-* / cuda-drivers / cuda）"
