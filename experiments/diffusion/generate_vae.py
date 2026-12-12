from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from diffusers.models.attention_processor import AttnProcessor
from safetensors.torch import save_file

from generate import digest


def load_vae():
    root = Path('target/checkpoint/vae')
    config = root / 'config.json'
    weights = root / 'diffusion_pytorch_model.bin'
    assert digest(config.read_bytes()) == '4f7a9bc12f15c2caf86964323f599741e4bd6efa9853fe9eacc1c1426fca210f'
    assert digest(weights.read_bytes()) == '56861600bf1a29357ccb828f66ed2a1747b9026c894ab47aaacb082b20673f41'
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    model, info = AutoencoderKL.from_pretrained(root, use_safetensors=False, low_cpu_mem_usage=False, output_loading_info=True)
    assert not any(info.values()), info
    model.set_attn_processor(AttnProcessor())
    return model


@torch.inference_mode()
def generate():
    model = load_vae()
    state = {k: v.contiguous() for k, v in model.state_dict().items() if k.startswith(('decoder.', 'post_quant_conv.'))}
    for source, folder in [('tensil', 'results'), ('diffusers', 'fixture/tensors')]:
        for prefix in ('', 'decoy.'):
            path = f'target/{folder}/{prefix}call6.scheduler.next_latent.f32'
            latent = torch.from_numpy(np.fromfile(path, dtype='<f4')).reshape(1, 4, 6, 10)
            name = f'{source}.{prefix}'
            state[name + 'latent'] = latent
            state[name + 'decoded'] = model.decode(latent / model.config.scaling_factor).sample.contiguous()
            state[name + 'unscaled'] = model.decode(latent).sample.contiguous()
    save_file(state, 'target/vae.safetensors')


if __name__ == '__main__':
    generate()
