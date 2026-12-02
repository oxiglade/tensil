# Three guided U-Net calls

This correctness check runs the U-Net from `hf-internal-testing/tiny-stable-diffusion-torch` at `a88cdfbd91f96ec7f61eb7484b652ff0f4ee701d`. It starts with a `[1, 4, 6, 10]` latent and `[2, 7, 32]` text embeddings in unconditional/conditional order. Each call runs both conditions together and applies classifier-free guidance at 3.5.

The first PNDM call at 801 predicts a trial latent for 601. The second runs the U-Net on that trial at 601, averages the first two guided predictions and corrects the *original* latent. The third runs at 601 on the corrected latent and advances to 401 with `(3 * third_prediction - first_prediction) / 2`.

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

For each call the runner writes both predictions, the guided prediction and the next latent as contiguous little-endian FP32 tensors with shape `[1, 4, 6, 10]`. The second and third calls use the filename prefixes `call2.` and `call3.`. It compares every element to Diffusers and fails on non-finite error or maximum absolute error above `2e-5`.

The default backend is Scalar. To use Metal on macOS or CUDA on x86-64 Linux, pass `--features metal` or `--features cuda` to Cargo and append `metal` or `cuda` after `target/results`.

The caller prepares one graph and reserves its buffers once. It runs the three calls first with the latent shifted by 0.25 and the text batches swapped, then with the original inputs. Each trajectory starts with NaNs in its outputs and binds previous results directly to the next call. The caller counts Rust allocations on the calling thread from input fill through the final host reads and requires zero. There is no text encoder, VAE, image generation or performance measurement.
