"""One forward and one backward pass of a small H-Net on encoded ECG. Needs an NVIDIA GPU.

    python hnet_forward.py

Run on the rented machine after the steps in SETUP-CLOUD.md, with the H-Net code installed
and the files of data/encoded/ present. This is a check that the code runs, not training.
"""

import math

import torch
import torch.nn.functional as F
from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig
from hnet.models.mixer_seq import HNetForCausalLM
from hnet.utils.train import load_balancing_loss

from ecg_data import LEVELS, load_encoded

TARGET_CHUNK = 8  # samples per chunk the extra loss term aims for; a placeholder until the real runs

# One stage of chunking. Outside: 2 Mamba layers before the cut and 2 after, width 256.
# Inside, on the chunks: 4 Transformer layers, width 384.
config = HNetConfig(
    arch_layout=["m2", ["T4"], "m2"],
    d_model=[256, 384],
    d_intermediate=[0, 1536],
    vocab_size=LEVELS,
    ssm_cfg=SSMConfig(chunk_size=256, d_conv=4, d_state=64, expand=2),
    attn_cfg=AttnConfig(num_heads=[4, 6], rotary_emb_dim=[32, 32], window_size=[1023, -1]),
)

device = "cuda"
model = HNetForCausalLM(config, device=device, dtype=torch.float32)
model.init_weights()
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")

levels = load_encoded()[0]
batch = torch.from_numpy(levels[:8]).long().to(device)  # 8 recordings, 1,000 samples each
inputs, targets = batch[:, :-1], batch[:, 1:]            # predict each sample from the ones before it
mask = torch.ones_like(inputs, dtype=torch.bool)         # every position is real, nothing is padding

with torch.autocast("cuda", dtype=torch.bfloat16):
    output = model(inputs, mask=mask)

router = output.bpred_output[0]  # what the chunking step decided
prediction_loss = F.cross_entropy(output.logits.float().reshape(-1, LEVELS), targets.reshape(-1)) / math.log(2)
ratio_loss = load_balancing_loss(router, N=TARGET_CHUNK)
loss = prediction_loss + 0.03 * ratio_loss
loss.backward()

print("input", tuple(inputs.shape), "scores", tuple(output.logits.shape))
print(f"prediction loss {prediction_loss.item():.3f} bits per sample ({math.log2(LEVELS):.3f} would be blind guessing)")
print(f"ratio loss {ratio_loss.item():.3f}")
print("cut probability", tuple(router.boundary_prob.shape), "cut yes or no", tuple(router.boundary_mask.shape))
cuts = router.boundary_mask[0].nonzero().flatten().tolist()
print(f"recording 0: {len(cuts)} cuts in {inputs.shape[1]} samples, one every {inputs.shape[1] / len(cuts):.1f} samples on average")
print("first cut positions:", cuts[:30])
grad = sum(p.grad.float().norm().item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
print(f"backward pass done, gradient size {grad:.3f}")
