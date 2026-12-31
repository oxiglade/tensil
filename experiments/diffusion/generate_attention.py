from hashlib import sha256
from pathlib import Path

import diffusers
import torch
from diffusers.models.attention_processor import Attention
from safetensors.torch import save_file
from torch.nn.functional import scaled_dot_product_attention


@torch.inference_mode()
def generate(cross):
    print('torch', torch.__version__, 'diffusers', diffusers.__version__)
    torch.set_num_threads(1)
    torch.manual_seed(1)
    model = Attention(query_dim=320, cross_attention_dim=768 if cross else None,
                      heads=8, dim_head=40).eval()
    x = torch.randn(2, 4096, 320)
    context = torch.randn(2, 77, 768) if cross else None
    # Keep attention selective without saturating the softmax.
    gain = 2.0 if cross else 2.45
    model.to_q.weight.mul_(gain)
    model.to_k.weight.mul_(gain)
    single = model(x, context)
    tensors = {'attn.' + name: value.clone() for name, value in model.state_dict().items()}
    tensors['input'] = x
    if cross:
        tensors['context'] = context
        context = context.double()
    model.double()
    x = x.double()
    reference = model(x, context)
    tensors['output'] = reference.float().contiguous()
    limit = torch.tensor([2.0542518e-6 if cross else 2.4124831e-6], dtype=torch.float32)
    measured = (4 * (single - reference).abs().max()).float().item()
    if not 0 < measured <= limit.item():
        raise ValueError(f'expected 0 < 4 x max FP32 error <= {limit.item()}, got {measured}')
    tensors['limit'] = limit
    print('max', reference.abs().max().item(), 'RMS', reference.square().mean().sqrt().item(),
          '4 x max FP32 error', measured, 'limit', limit.item())

    def heads(values, count=8):
        return values.reshape(2, -1, count, 320 // count).transpose(1, 2)

    def project(values):
        return model.to_out[0](values.transpose(1, 2).reshape(2, 4096, 320))

    def wrong(name, output):
        error = (output - reference).abs().max()
        print(name, error.item())
        assert error > 100 * limit
        tensors[name] = error.float().reshape(1)

    kv = context if cross else x
    projections = model.to_q(x), model.to_k(kv), model.to_v(kv)
    q, k, v = map(heads, projections)
    torch.testing.assert_close(project(scaled_dot_product_attention(q, k, v)), reference)
    effective = []
    peak = 0
    reversed_axis = torch.empty_like(q)
    for batch in range(2):
        for head in range(8):
            i = batch, head
            scores = q[i] @ k[i].T / 40**0.5
            p = scores.softmax(1)
            effective.append(p.square().sum(1).reciprocal())
            peak = max(peak, p.max().item())
            reversed_axis[i] = scores.softmax(0) @ v[i]
    print('effective keys p01/p50/p90', torch.cat(effective).quantile(
        torch.tensor([.01, .5, .9], dtype=torch.float64)).tolist(), 'peak probability', peak)
    wrong('query_axis', project(reversed_axis))
    wrong('unscaled', project(scaled_dot_product_attention(q, k, v, scale=1.0)))
    wrong('model_scale', project(scaled_dot_product_attention(q, k, v, scale=320**-0.5)))
    if cross:
        wrong('context_batch', model(x, context.flip(0)))
        wrong('token_order', project(scaled_dot_product_attention(q, k, v.flip(2))))
    else:
        wrong('swapped_qk', project(scaled_dot_product_attention(k, q, v)))
    wrong('split', project(scaled_dot_product_attention(*(heads(p, 40) for p in projections))))
    wrong('no_transpose', project(scaled_dot_product_attention(
        *(p.reshape(2, 8, -1, 40) for p in projections))))
    wrong('reversed_v', project(scaled_dot_product_attention(q, k, v.flip(1))))
    wrong('batch', reference.flip(0))
    wrong('no_bias', reference - model.to_out[0].bias)
    path = Path('target/cross.safetensors' if cross else 'target/attention.safetensors')
    save_file(tensors, path)
    print(sha256(path.read_bytes()).hexdigest(), path)


if __name__ == '__main__':
    generate(cross=True)
    generate(cross=False)
