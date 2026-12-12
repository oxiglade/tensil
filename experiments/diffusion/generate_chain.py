import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load, save_file

from generate import digest, load_unet
from generate_vae import load_vae


@torch.inference_mode()
def generate(prompt, large):
    prefix = 'prompt-' if prompt else ''
    path = Path(f'target/{prefix}clip.safetensors')
    data = path.read_bytes()
    assert digest(data) == path.with_suffix('.sha256').read_text()
    clip = load(data)
    text = clip['original']
    unet, scheduler = load_unet(Path('target/checkpoint'))
    vae = load_vae()
    if large:
        prefix = 'large-'
        initial = ((torch.arange(4 * 64 * 64) * 37 + 11) % 257 - 128).float().reshape(1, 4, 64, 64) / 128
    else:
        initial = torch.from_numpy(np.fromfile('target/fixture/tensors/input.latent.f32', dtype='<f4')).reshape(1, 4, 6, 10)
    state = {'initial': initial}
    cases = [('original', text), ('duplicated', text[[0, 0]]), ('swapped', text.flip(0))]
    if prompt:
        cases.extend([('pad', clip['pad']), ('short', text[:, :7])])
    for name, embeddings in cases:
        scheduler.set_timesteps(5)
        assert scheduler.timesteps.tolist() == [801, 601, 601, 401, 201, 1]
        x = initial
        for t in scheduler.timesteps.tolist():
            batch = scheduler.scale_model_input(x.repeat(2, 1, 1, 1), t)
            u, c = unet(batch, t, encoder_hidden_states=embeddings).sample.chunk(2)
            x = scheduler.step(u + 3.5 * (c - u), t, x).prev_sample
        state[name + '.rgb'] = vae.decode(x / vae.config.scaling_factor).sample.contiguous()
        if name != 'short':
            state[name + '.latent'] = x
            state[name + '.unscaled'] = vae.decode(x).sample.contiguous()
    save_file(state, f'target/{prefix}chain.safetensors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt', action='store_true')
    parser.add_argument('--large', action='store_true', help='use the 77-position prompt with a 64 by 64 latent')
    args = parser.parse_args()
    generate(args.prompt or args.large, args.large)
