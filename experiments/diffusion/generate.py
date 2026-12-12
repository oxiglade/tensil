import argparse
import hashlib
import json
import platform
import re
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers import PNDMScheduler, UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor
from safetensors.torch import save_file


REPO = 'hf-internal-testing/tiny-stable-diffusion-torch'
REVISION = 'a88cdfbd91f96ec7f61eb7484b652ff0f4ee701d'
CHECKPOINT = {
    'unet/config.json': 'ca283de815a4b1cae9cbedf01daed6310bf072dbedfd52ff161e377e7eb18f40',
    'unet/diffusion_pytorch_model.bin': '228772f10e985dbe23aa818dc665754ad635d043e2d18c1a5cf1b1b8d34961a4',
    'scheduler/scheduler_config.json': '8335df29b53da12e9aeca35b1c2e60d88b23eae4cc5ad3d07efdcd7f003cc343',
}
ATTENTION = 'down_blocks.1.attentions.0.transformer_blocks.0.attn2'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_unet(checkpoint, export_weights=None):
    assert (torch.__version__, diffusers.__version__, np.__version__) == ('2.8.0+cpu', '0.35.2', '2.2.6')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = False
    torch.manual_seed(0)

    for name, expected in CHECKPOINT.items():
        assert digest((checkpoint / name).read_bytes()) == expected, name
    unet = UNet2DConditionModel.from_config(json.loads((checkpoint / 'unet/config.json').read_text()))
    state = torch.load(checkpoint / 'unet/diffusion_pytorch_model.bin', map_location='cpu', weights_only=True)
    assert len(state) == 304 and all(x.dtype == torch.float32 for x in state.values())
    unet.load_state_dict(state, strict=True)
    unet.eval()
    unet.set_attn_processor(AttnProcessor())
    if export_weights is not None:
        save_file({k: v.contiguous() for k, v in state.items()}, export_weights)

    scheduler = PNDMScheduler.from_config(json.loads((checkpoint / 'scheduler/scheduler_config.json').read_text()))
    return unet, scheduler


@torch.inference_mode()
def generate(checkpoint, output, export_weights):
    unet, scheduler = load_unet(checkpoint, export_weights)
    scheduler.set_timesteps(5, device='cpu')
    t, prev_t = map(int, scheduler.timesteps[:2])
    assert (t, prev_t, scheduler.counter, len(scheduler.ets)) == (801, 601, 0, 0)
    assert scheduler.config.skip_prk_steps and scheduler.config.prediction_type == 'epsilon'
    guidance = 3.5
    latent = ((torch.arange(240) * 37 + 11) % 257 - 128).float().reshape(1, 4, 6, 10) / 128
    index = torch.arange(7 * 32).reshape(7, 32)
    text = torch.stack(((index * 17 + 5) % 113 - 56, (index * 29 + 31) % 127 - 63)).float() / 64
    batch_latent = scheduler.scale_model_input(latent.expand(2, -1, -1, -1).contiguous(), t)
    values = {'input.latent': latent, 'input.unet_latent': batch_latent, 'input.text_embeddings': text}
    layouts = {'input.latent': 'NCHW', 'input.unet_latent': 'NCHW', 'input.text_embeddings': 'NTC'}

    def capture(name, layout, unwrap=False):
        def hook(_module, _args, result):
            assert name not in values, name
            values[name] = (result[0] if unwrap else result).detach().clone()
            layouts[name] = layout
        return hook

    def before_projection(_module, args):
        values['attention_probe.mixed_values'] = args[0].detach().clone()
        layouts['attention_probe.mixed_values'] = 'NQC'

    handles = []
    modules = dict(unet.named_modules())
    for name, module in modules.items():
        if name in ('time_proj', 'time_embedding'):
            handles.append(module.register_forward_hook(capture(name, 'NC')))
        elif name in ('conv_in', 'conv_norm_out', 'conv_act', 'conv_out') or re.fullmatch(
            r'(?:down_blocks\.\d+|mid_block|up_blocks\.\d+)\.(?:resnets|downsamplers|upsamplers)\.\d+', name
        ):
            handles.append(module.register_forward_hook(capture(name, 'NCHW')))
        elif re.fullmatch(r'(?:down_blocks\.\d+|mid_block|up_blocks\.\d+)\.attentions\.\d+', name):
            handles.append(module.register_forward_hook(capture(name, 'NCHW', unwrap=True)))
        elif re.fullmatch(r'.+\.transformer_blocks\.\d+\.(attn1|attn2|ff)', name):
            handles.append(module.register_forward_hook(capture(name, 'NQC')))
    for suffix, layout in [('to_q', 'NQC'), ('to_k', 'NTC'), ('to_v', 'NTC'), ('to_out.0', 'NQC')]:
        handles.append(modules[f'{ATTENTION}.{suffix}'].register_forward_hook(capture(f'{ATTENTION}.{suffix}', layout)))
    handles.append(modules[f'{ATTENTION}.to_out.0'].register_forward_pre_hook(before_projection))

    prediction = unet(batch_latent, t, encoder_hidden_states=text).sample
    for handle in handles:
        handle.remove()
    assert sum(k.endswith('.attn2') for k in values) == 6
    assert sum(re.search(r'\.resnets\.\d+$', k) is not None for k in values) == 12
    single = torch.cat([unet(latent, t, encoder_hidden_states=text[i:i+1]).sample for i in range(2)])
    torch.testing.assert_close(prediction, single, atol=3e-6, rtol=3e-6)
    assert float((prediction[1] - prediction[0]).abs().max()) > 0.01

    n, q_len, channels = values[ATTENTION + '.to_q'].shape
    k_len = text.shape[1]
    heads = modules[ATTENTION].heads
    width = channels // heads
    assert (n, heads, q_len, k_len, width) == (2, 8, 15, 7, 8)
    q, k, v = [values[f'{ATTENTION}.to_{kind}'].reshape(n, -1, heads, width).transpose(1, 2)
               for kind in ('q', 'k', 'v')]
    scores = (q @ k.transpose(-1, -2)) * width ** -0.5
    probs = torch.softmax(scores, dim=-1)
    mixed = (probs @ v).transpose(1, 2).reshape(n, q_len, channels)
    torch.testing.assert_close(mixed, values['attention_probe.mixed_values'], atol=3e-7, rtol=3e-6)
    values.update({'attention_probe.scores': scores, 'attention_probe.probabilities': probs})
    layouts.update({'attention_probe.scores': 'NHQT', 'attention_probe.probabilities': 'NHQT'})

    errors = []

    def trajectory(initial, embeddings, first=None):
        scheduler.set_timesteps(5, device='cpu')
        assert scheduler.timesteps.tolist() == [801, 601, 601, 401, 201, 1]
        assert scheduler.counter == 0 and not scheduler.ets
        sample = initial
        result = {}
        predictions = []
        for i, ts in enumerate(scheduler.timesteps.tolist()):
            prefix = f'call{i+1}.' if i else ''
            batch = scheduler.scale_model_input(sample.expand(2, -1, -1, -1).contiguous(), ts)
            pred = first if i == 0 and first is not None else unet(batch, ts, encoder_hidden_states=embeddings).sample
            u, c = pred.chunk(2)
            guided = u + guidance * (c - u)
            next_latent = scheduler.step(guided, ts, sample).prev_sample
            assert (scheduler.counter, len(scheduler.ets)) == (i + 1, [1, 1, 2, 3, 4, 4][i])
            predictions.append(guided.double())
            terms = [[(0, 1)], [(1, 1/2), (0, 1/2)], [(2, 3/2), (0, -1/2)],
                     [(3, 23/12), (2, -16/12), (0, 5/12)], [(4, 55/24), (3, -59/24), (2, 37/24), (0, -9/24)],
                     [(5, 55/24), (4, -59/24), (3, 37/24), (2, -9/24)]]
            eps = sum(predictions[j] * w for j, w in terms[i])
            base = initial if i == 1 else sample
            start = 801 if i < 2 else ts
            a, b = [float(scheduler.alphas_cumprod[j]) for j in (start, max(start - 200, 0))]
            assert not scheduler.config.set_alpha_to_one
            clean = (base.double() - (1 - a) ** .5 * eps) / a ** .5
            reconstructed = b ** .5 * clean + (1 - b) ** .5 * eps
            torch.testing.assert_close(next_latent.double(), reconstructed, atol=5e-7, rtol=5e-7)
            errors.append(float((next_latent.double() - reconstructed).abs().max()))
            for name, value in [('prediction.unconditional', u), ('prediction.conditional', c),
                                ('prediction.guided', guided), ('scheduler.next_latent', next_latent)]:
                result[prefix + name] = value
            sample = next_latent
        return result

    final = trajectory(latent, text, prediction)
    values.update(final)
    layouts.update({k: 'NCHW' for k in final})

    shifted, swapped = latent + 0.25, text.flip(0)
    decoy = {'input.latent': shifted, 'input.text_embeddings': swapped, **trajectory(shifted, swapped)}
    for name, value in decoy.items():
        assert float((value - values[name]).abs().max()) > 0.01, name
        values['decoy.' + name] = value
        layouts['decoy.' + name] = layouts[name]

    (output / 'tensors').mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, tensor in values.items():
        assert tensor.dtype == torch.float32 and torch.isfinite(tensor).all(), name
        path = Path('tensors') / f'{name}.f32'
        data = tensor.contiguous().numpy().astype('<f4', copy=False).tobytes()
        (output / path).write_bytes(data)
        tensors[name] = {'file': path.as_posix(), 'shape': list(tensor.shape), 'layout': layouts[name],
                         'dtype': 'little-endian float32', 'sha256': digest(data)}
    manifest = {
        'checkpoint': {'repo': REPO, 'revision': REVISION, 'sha256': CHECKPOINT},
        'source_sha256': digest(Path(__file__).read_bytes()),
        'runtime': {'device': 'cpu', 'arch': platform.machine(), 'python': platform.python_version(),
                    'torch': torch.__version__, 'numpy': np.__version__, 'diffusers': diffusers.__version__,
                    'intraop_threads': 1, 'interop_threads': 1, 'mkldnn': False, 'attention': 'AttnProcessor'},
        'batch_order': ['unconditional', 'conditional'], 'guidance_scale': guidance,
        'attention_probe': {'module': ATTENTION, 'heads': heads, 'head_width': width,
                            'query_length': q_len, 'text_length': k_len},
        'scheduler': {'class': 'PNDMScheduler', 'mode': 'complete PLMS trajectory with fresh state',
                      'num_inference_steps': 5, 'timesteps': scheduler.timesteps.tolist(),
                      'counter_before': 0, 'counter_after': scheduler.counter, 'prediction_type': 'epsilon',
                      'alphas_cumprod': {j: float(scheduler.alphas_cumprod[j]) for j in (801, 601, 401, 201, 1, 0)}},
        'validation': {
            'strict_loaded_fp32_tensors': len(unet.state_dict()),
            'cfg_branch_max_abs_difference': float((prediction[1] - prediction[0]).abs().max()),
            'batched_vs_separate_max_abs_error': float((prediction - single).abs().max()),
            'attention_reconstruction_max_abs_error': float((mixed - values['attention_probe.mixed_values']).abs().max()),
            'pndm_fp64_reconstruction_max_abs_error': max(errors),
        },
        'tensors': tensors,
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'tensor_count': len(tensors), **manifest['validation']}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--export-weights', type=Path, help='Optional separate safetensors copy of the verified state dict')
    args = p.parse_args()
    generate(args.checkpoint, args.output, args.export_weights)
