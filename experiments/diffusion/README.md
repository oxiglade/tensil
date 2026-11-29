# One guided U-Net step

This correctness check runs the U-Net from `hf-internal-testing/tiny-stable-diffusion-torch` at `a88cdfbd91f96ec7f61eb7484b652ff0f4ee701d`. It uses the supplied Diffusers fixture: a `[1, 4, 6, 10]` latent, `[2, 7, 32]` text embeddings in unconditional/conditional order, and timestep 801. The caller duplicates the latent, runs both conditions together, applies classifier-free guidance at 3.5, and takes the first PNDM PLMS step from 801 to 601 with no history.

From `experiments/diffusion`, generate the CPU reference and export the checkpoint weights. The generator checks the SHA-256 of each download before loading it.

```sh
set -eu
base=https://huggingface.co/hf-internal-testing/tiny-stable-diffusion-torch
rev=a88cdfbd91f96ec7f61eb7484b652ff0f4ee701d
mkdir -p target/checkpoint/unet target/checkpoint/scheduler
for f in unet/config.json scheduler/scheduler_config.json unet/diffusion_pytorch_model.bin; do
    curl -fLsS "$base/resolve/$rev/$f" -o "target/checkpoint/$f"
done
uv venv --python 3.13 target/venv
uv pip install --python target/venv/bin/python -r requirements.lock \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
HF_HUB_OFFLINE=1 target/venv/bin/python generate.py --checkpoint target/checkpoint \
    --output target/fixture --export-weights target/unet.safetensors
cargo run --locked --release -- target/unet.safetensors target/fixture target/results
```

The runner writes both predictions, the guided prediction, and the next latent as contiguous little-endian FP32 tensors with shape `[1, 4, 6, 10]`. It compares every element to the fixture and fails on non-finite error or maximum absolute error above `2e-5`.

The default backend is Scalar. To use Metal on macOS or CUDA on x86-64 Linux, pass `--features metal` or `--features cuda` to Cargo and append `metal` or `cuda` after `target/results`.

The caller prepares one graph and reserves its input and output buffers once. It first runs with the latent shifted by 0.25 and the text batches swapped, then refills the same buffers with the original inputs. Diffusers generates separate references for both runs. Each run poisons its four output buffers with NaNs and counts Rust allocations from filling the inputs through reading the outputs. The count must be zero. There is no text encoder, VAE, image generation, or performance measurement.
