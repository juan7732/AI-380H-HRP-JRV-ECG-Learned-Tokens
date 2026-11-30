#!/bin/bash
# Build the H-Net environment on a rented NVIDIA machine. See SETUP-CLOUD.md.
#
#   bash /workspace/ecg/setup_cloud.sh
#
# Expects the RunPod image "PyTorch 2.7.1, CUDA 12.8.1, Ubuntu 24.04" (PyTorch is already
# installed in it) and a volume mounted at /workspace. Everything is installed onto the
# volume, so it survives a stop. Safe to rerun: finished steps are skipped by pip and git.

set -euxo pipefail
cd /workspace

# 1. The H-Net code, at the commit this project read.
[ -d hnet ] || git clone https://github.com/goombalab/hnet.git
git -C hnet checkout 3673fe1217ebeb0d1438c7c71d58d32bdd190ec2

# 2. A Python environment on the volume that reuses the image's PyTorch.
[ -d venv ] || python -m venv --system-site-packages venv
source venv/bin/activate

# 3. Plain Python packages: the H-Net ones, then the ones ecg_data.py and baseline.py use.
#    transformers is pinned to a mid-2025 version: mamba_ssm imports names from it that
#    version 5 removed (ImportError: GreedySearchDecoderOnlyOutput).
pip install ninja einops optree regex omegaconf "transformers==4.53.2"
pip install pandas wfdb matplotlib

# 4. The three compiled packages, at the versions the H-Net code pins.
#    --no-build-isolation makes them compile against the PyTorch that is installed here.
#    Without it pip downloads the newest PyTorch just for the build, and the result does not load.
export MAX_JOBS=16
pip install --no-build-isolation "causal_conv1d @ git+https://github.com/Dao-AILab/causal-conv1d.git@e940ead2fd962c56854455017541384909ca669f"
pip install --no-build-isolation "mamba_ssm @ git+https://github.com/state-spaces/mamba.git@a6a1dae6efbf804c9944a0c2282b437deb4886d8"
pip install --no-build-isolation flash_attn==2.8.0.post2

# 5. The H-Net package itself, without letting pip touch the packages above.
pip install --no-deps -e hnet

# 6. Check that everything loads and report the versions.
python - <<'EOF'
import torch, triton, mamba_ssm, flash_attn, causal_conv1d, einops, omegaconf
import hnet.models.mixer_seq
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| gpu", torch.cuda.get_device_name(0))
print("triton", triton.__version__, "| mamba_ssm", mamba_ssm.__version__, "| flash_attn", flash_attn.__version__, "| causal_conv1d", causal_conv1d.__version__)
print("SETUP OK")
EOF
