# Six guided U-Net calls

This correctness check runs the U-Net from `hf-internal-testing/tiny-stable-diffusion-torch` at `a88cdfbd91f96ec7f61eb7484b652ff0f4ee701d`. It starts with a `[1, 4, 6, 10]` latent and `[2, 7, 32]` text embeddings in unconditional/conditional order. Each call runs both conditions together and applies classifier-free guidance at 3.5.

The first PNDM call at 801 predicts a trial latent for 601. The second runs the U-Net on that trial at 601, averages the first two guided predictions and corrects the *original* latent. The third runs at 601 on the corrected latent and advances to 401 with `(3 * third_prediction - first_prediction) / 2`.

Calls 4 and 5 use three and four guided predictions, respectively. Call 6 drops the first prediction and uses calls 6, 5, 4 and 3. This last call uses the checkpoint's final alpha (the cumulative alpha at index 0).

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

For each call the runner writes both predictions, the guided prediction and the next latent as contiguous little-endian FP32 tensors with shape `[1, 4, 6, 10]`. Shifted inputs use the filename prefix `decoy.`; calls after the first add `call2.` through `call6.`. It compares every element to Diffusers and fails on non-finite error or maximum absolute error above `2e-5` at any call. It also writes the surviving bounded buffers with the prefix `bounded.`. A numerical mismatch or nonzero allocation count fails the run after it reports both trajectories and writes all 64 files.

The default backend is Scalar. To use Metal on macOS or CUDA on x86-64 Linux, pass `--features metal` or `--features cuda` to Cargo and append `metal` or `cuda` after `target/results`.

The caller prepares one graph and reserves its buffers once. It runs the trajectory with the latent shifted by 0.25 and the text batches swapped, then with the original inputs. Each trajectory runs twice: once with separate destinations so every output survives for comparison, then with two latent buffers, four guided prediction buffers and a single unconditional/conditional pair. Neither run reads or refills intermediate state on the host. All eight final buffers from the bounded run must match the corresponding fresh outputs bit for bit. Both runs count Rust allocations on the calling thread through their final host reads and require zero. The six calls use synthetic embeddings and stop at the final latent.

## CLIP hidden states

This separate Scalar test compares the five-layer encoder’s final hidden states with Transformers. Changing the first or last token of the second sequence must affect that position and every later one in that sequence only. Replaying the original input must reproduce every bit. The `5e-6` limit allows five times the observed maximum error (`9.54e-7`). Removing the causal mask or replacing QuickGELU with GELU must exceed it.

Use `base` and `rev` from above and a separate environment because Transformers and the Diffusers lock require different versions of `huggingface-hub`.

```sh
mkdir -p target/checkpoint/text_encoder
for f in config.json pytorch_model.bin; do
    curl -fLsS "$base/resolve/$rev/text_encoder/$f" -o "target/checkpoint/text_encoder/$f"
done
uv venv --python 3.13 target/clip-env
uv pip install --python target/clip-env/bin/python torch==2.8.0+cpu numpy==2.2.6 safetensors==0.6.2 transformers==4.57.3 \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
HF_HUB_OFFLINE=1 target/clip-env/bin/python generate_clip.py
cargo test --locked --release clip_hidden_states -- --ignored
```

## VAE decoder

After the six calls, decode both trajectories’ final latents from Tensil and Diffusers. The two decoders receive the same four inputs so the comparison isolates the decoder. On Scalar the maximum absolute error was `1.02e-6` or less. The test allows `5e-6` on each float RGB value and requires the unscaled reference to exceed that limit. The count of matching 8-bit values is informational.

```sh
mkdir -p target/checkpoint/vae
for f in config.json diffusion_pytorch_model.bin; do
    curl -fLsS "$base/resolve/$rev/vae/$f" -o "target/checkpoint/vae/$f"
done
HF_HUB_OFFLINE=1 target/venv/bin/python generate_vae.py
cargo test --locked --release vae_decoded_latents -- --ignored
```

## From token IDs to RGB

After the steps above, run the combined Scalar test. `generate_clip.py` writes a SHA-256 alongside `clip.safetensors`. The Diffusers environment verifies that file before using the same `original` hidden states the CLIP test checks. Tensil starts from the fixed token IDs and passes CLIP’s output straight to the six U-Net calls, then passes the final latent to the VAE.

```sh
HF_HUB_OFFLINE=1 target/venv/bin/python generate_chain.py
cargo test --locked --release tokens_to_rgb -- --ignored --nocapture
```

The final latent and RGB limits are `7e-5` and `1e-5`, about five and four times the largest errors observed on x86-64 Scalar (`1.383e-5` and `2.444e-6`). These limits include upstream errors. The synthetic runner still checks each call at `2e-5`.

Duplicating the unconditional row must eliminate the prediction difference. Both duplication and swapping the rows must change the image. Decoding without latent scaling must miss the RGB limit. Replaying the original input and copying both intermediate buffers through the host must each reproduce the final latent and RGB bits. All eight runs require zero Rust allocations on the calling thread from input fill through output reads. The 8-bit match count is informational.

## A prompt at all 77 positions

The optional Transformers generator tokenizes an empty string and `a lighthouse by the sea` with the checkpoint’s tokenizer. It writes the strings to `target/prompts.json` and the two rows to `target/prompt-clip-ids.json`. The empty row starts with `0` followed by 76 copies of `1` (end of text and padding). The hand-picked seven-token row starts with `0, 2` instead. CLIP keeps its causal mask. Neither CLIP nor the U-Net masks out padding.

Run these commands after the checkpoint, U-Net and VAE steps above, using the same two Python environments:

```sh
mkdir -p target/checkpoint/tokenizer
for f in merges.txt vocab.json tokenizer_config.json special_tokens_map.json; do
    curl -fLsS "$base/resolve/$rev/tokenizer/$f" -o "target/checkpoint/tokenizer/$f"
done
HF_HUB_OFFLINE=1 target/clip-env/bin/python generate_clip.py --prompt
HF_HUB_OFFLINE=1 target/venv/bin/python generate_chain.py --prompt
cargo test --locked --release prompt_ -- --ignored --nocapture
```

The prompt ends at position 14, counting from zero. Changing padding at position 40 must leave earlier hidden states bit-identical, change every position from 40 onward and change the decoded image. On x86-64 Scalar the largest RGB change was `0.00345`. Giving the U-Net only the first seven positions changed RGB by `0.197`. This tiny random checkpoint produces noise. These checks cover tensor shapes and how the stages use the text, not image quality.

The 77-position limits for hidden states, final latent and RGB are `7.3e-6`, `7e-5` and `1.1e-5`, about five times the observed maxima of `1.446e-6`, `1.383e-5` and `2.146e-6`. The seven-position limits stay unchanged.

## Check the same fixtures on a GPU

After generating both sets of fixtures, run Scalar first on the same host. Set `gpu=metal` on macOS or `gpu=cuda` on x86-64 Linux. The device test runs both CLIP lengths and the VAE before the two complete chains. Each check uses the same references and limits as Scalar.

```sh
set -e
gpu=metal
export DIFFUSION_SNAPSHOTS=$(mktemp -d)
for backend in scalar "$gpu"; do
    cargo run --locked --release --features "$gpu" -- target/unet.safetensors target/fixture \
        "$DIFFUSION_SNAPSHOTS/$backend-runner" "$backend"
    if [ "$backend" = scalar ]; then
        for stage in clip vae chain; do
            cargo test --locked --release --features "$gpu" -- --ignored --nocapture --test-threads=1 --skip large_latent_to_rgb "step::$stage::"
        done
    else
        cargo test --locked --release --features "$gpu" -- --ignored --nocapture --test-threads=1 --exact "step::device::$gpu"
    fi
done
```

`DIFFUSION_SNAPSHOTS` is optional. When set, the tests write little-endian FP32 files after the allocation checks. Names identify the backend, context length, stage and input. Hidden states have shape `[2, positions, 32]`, each denoiser output `[1, 4, 6, 10]` and RGB `[1, 3, 12, 20]`. Comparing snapshots measures backend differences. To confirm GPU execution, trace the plan submissions separately.

## A 64×64 latent

After generating the 77-position prompt, run the same controls at a larger spatial size. The tiny VAE doubles each dimension, so this produces 128×128 RGB. Its attention covers 4,096 tokens, as in Stable Diffusion 1.5 at 512×512. The tiny U-Net attends only after downsampling, at 1,024 tokens. Testing the 4,096-token U-Net level and the 8× decoder requires the full model. Keep the 6×10 case to catch height and width swaps.

```sh
HF_HUB_OFFLINE=1 target/venv/bin/python generate_chain.py --large
cargo test --locked --release large_latent_to_rgb -- --ignored --nocapture
```

Run Scalar first on the same host. The 64×64 Metal and CUDA tests are separate from the 6×10 checks. Neither has run on hardware yet.

```sh
gpu=metal # or cuda
cargo test --locked --release --features "$gpu" -- --ignored --nocapture --exact "step::device::large_$gpu"
```

The large case uses `1.8e-4` for the final latent and `2.2e-5` for RGB, about five times the largest absolute errors observed on x86-64 Scalar (`3.529e-5` and `4.322e-6`). Its snapshot names include `.large.` so they can share a directory with the smaller cases.

## U-Net blocks at 64 × 64 and one CLIP layer

These Scalar tests run individual blocks with synthetic weights. They need no checkpoint. Each test compares every output to a Diffusers or Transformers FP64 reference rounded to FP32, then requires a bitwise match on replay from copied inputs. Both runs share a prepared plan and must allocate nothing on the calling thread. Preparation must fail one byte below the scratch budget and succeed at the limit.

Use the two Python environments above on x86-64 Linux. The fixture hashes depend on PyTorch 2.8.0+cpu, Diffusers 0.35.2 and Transformers 4.57.3. The tests check them with `shasum`. Allow just over 2 GiB of RAM for scratch alone.

```sh
HF_HUB_OFFLINE=1 target/venv/bin/python generate_attention.py
HF_HUB_OFFLINE=1 target/venv/bin/python generate_group_norm.py
HF_HUB_OFFLINE=1 target/venv/bin/python generate_downsample.py
HF_HUB_OFFLINE=1 target/clip-env/bin/python generate_clip_layer.py
HF_HUB_OFFLINE=1 target/venv/bin/python generate_stages.py
cargo test --locked --release -- --ignored step::blocks:: --nocapture --test-threads=1
```

The attention tests use two 4,096-token sequences with eight heads of width 40. Cross-attention projects keys and values from a separate `[2, 77, 768]` context. Swapping the context batches or reversing only the value tokens must exceed the limit by at least 100×.

| Block | Absolute error limit | Scratch bytes |
| --- | ---: | ---: |
| Self-attention | `2.4124831e-6` | 2,157,969,408 |
| Cross-attention | `2.0542518e-6` | 40,632,320 |
| Transformer group norm | Up to `3.24e-4` per group | 31,457,280 |
| Downsample `[2, 320, 64, 64]` | `2.125431e-5` | 5,242,880 |
| Downsample `[1, 4, 5, 9]` | `5.000556e-7` | 240 |
| CLIP encoder layer `[2, 77, 768]` | `9.128910e-6` | 6,150,144 |

The attention fixtures keep the original limits: four times the largest absolute difference between Diffusers in FP32 and FP64 on the original host. On AMD EPYC, only that measurement changed. The generator repeats the measurement on your CPU and requires the fourfold error, rounded to FP32, to be positive and no greater than the original limit. The Rust tests still check every byte of each file by SHA-256.

Each attention plan needs two score buffers. The third slot fits the larger of a key projection and the softmax reduction (one value per query per head).

For group norm and convolution, the generators also accumulate in sequential FP32 order and take four times the larger of the two errors against FP64. Group norm sets a separate limit for each of the 32 groups in each batch item. A single global limit would miss the error from dividing by 40,959 instead of 40,960. The odd-sized convolution checks the bottom and right padding that stride two skips on even inputs.

The CLIP fixture keeps the original limit of four times the sequential FP32 error, which exceeded the Transformers FP32 error. On AMD EPYC both errors were smaller. Only the limit word changed in the generated file. The generator checks both errors against the FP64 reference and requires each fourfold error, rounded to FP32, to be positive and no greater than the original limit.

The CLIP layer uses 12 causal attention heads of width 64 and a 3,072-wide QuickGELU projection. It uses the same encoder layer as the tiny CLIP tests. The two layer norms have distinct gains and biases so the test catches dropped or swapped parameters. The generator compares Transformers with an explicit FP64 calculation and checks that changing the mask, activation or residual connections breaks the comparison.

## Four-stage U-Net

`generate_stages.py` builds a synthetic U-Net with widths 64, 128, 256 and 256. The first three down blocks use eight attention heads of width 8, 16 and 32 respectively. The middle block uses eight heads of width 32. The up blocks mirror the down blocks. Reversing the attention flags must fail on a missing weight in the last down block.

Each group norm and layer norm has distinct gains and biases so the test catches dropped or swapped parameters. The generator checks this by swapping the first transformer's two attention norms.

The Scalar test runs one prediction at timestep 801 with an 8 × 16 latent and two 11-token contexts of width 48. It checks the unconditional, conditional and guided predictions separately. Each limit is four times the largest absolute difference between Diffusers FP32 and FP64 for that output. The replay and scratch checks above apply only to the individual blocks.
