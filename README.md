# omlx-nemochonk-dual-weight

Pure-Python dual-weight `MXFP4` decode patch and hardened serving launcher for running [`Guzzlabs/NemoChonk-Nano-95B-A7B-Derisked-MLX-MXFP4-MXFP8-MTP`](https://huggingface.co/Guzzlabs/NemoChonk-Nano-95B-A7B-Derisked-MLX-MXFP4-MXFP8-MTP) on Apple Silicon (96 GB+ unified memory) atop [`jundot/omlx` PR #6564](https://github.com/jundot/omlx/pull/6564) (`092a1117b517ba0e306ebccd001a0ff3aac08df3`) by `dsif2012`.

- **Model weights (Hugging Face):** [`Guzzlabs/NemoChonk-Nano-95B-A7B-Derisked-MLX-MXFP4-MXFP8-MTP`](https://huggingface.co/Guzzlabs/NemoChonk-Nano-95B-A7B-Derisked-MLX-MXFP4-MXFP8-MTP) (Mistral 5 Ecosystem Open-Weight License; Attribution notice: `2026 - Mistral`)
- **This repository (patches & scripts):** `serve.sh`, `smoke-test.sh`, and `patches/omlx-nemochonk-dual-weight-mxfp4.patch` under Apache License, Version 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)); `patches/mlx-lm-nemochonk-compat.patch` under MIT License ([`LICENSE-MIT`](LICENSE-MIT))

## Principal Results (Apple Mac Studio M5 Ultra 96 GB)

Guzzlabs-reported measurements (`mlx 0.32.5`, `mlx-lm 0.32.3` PR #2203, `jundot/omlx` PR #6564, `MTP d=1`, `5–6` interleaved samples, `max_tokens=256`, `reasoning_effort="low"`):

| Workload | No-MTP Baseline (`C0`) | Pristine `MTP d=1` (`A0`) | Dual-Weight `C5a` (Recommended) | Delta vs `A0` |
|---|---:|---:|---:|---:|
| Prose (`T=0`, median) | `94.84 tok/s` | `120.63 tok/s` | **`138.40 tok/s`** | `+14.7%` |
| Prose (`T=1.0, min_p=0.005`, median) | — | `114.53 tok/s` | **`133.06 tok/s`** | `+16.2%` |
| Code (`T=0`, median) | `94.60 tok/s` | `123.21 tok/s` *(Step 1 `H2`: `128.73`)* | **`154.59 tok/s`** | `+25.5%` *(+20.1% vs `H2`)* |
| Structured JSON (`T=0`, median) | — | — | **`144.88 tok/s`** | — |
| Active main decode weights | `5.305 GB/tok` | `5.305 GB/tok` | **`3.594 GB/tok`** | `-32.3%` |
| Settled wired RAM (free %) | — | `55.59 GiB` (`32%`) | **`57.16–58.32 GiB`** (`28–36%`) | `+1.6–2.7 GiB` |

> **Precision note:** Dual-weight `MXFP4` backbone decode (`T <= 4`) is **lossy** relative to the on-disk `MXFP8` projections. Prefill (`T > 4`), target `lm_head`, `LightningIndexer`, GDP recurrence (`decay_proj`/`beta_proj`), and lossless BF16/FP32 MoE router `gate` projections remain unchanged. The `4/4` bit-exact SHA-256 parity check covers only the draft-only `mtp_dense` quantization step (`C5a` vs `C4`), not universal mathematical equivalence.

## Requirements & Runtime Provenance

> **Do not apply this patch to stock `oMLX` releases (`0.8.6rc2`, `0.8.6`, `0.8.9`).** Upstream closed PR #6564 on December 18 without merging in favor of PR #6567 (`mistral_large5/`). Benchmarks were run on PR #6564 commit `bd2ef4683fcadd5255edf4e5312b4e484b820b26`; PR head `092a1117b517ba0e306ebccd001a0ff3aac08df3` by `dsif2012` is 1 commit ahead in `omlx/api/utils.py` and `tests/test_nemochonk.py` with identical patch target files.

- Apple Silicon Mac with **96 GB+ unified memory** (tested on M5 Ultra 96 GB)
- Python `3.12`, `mlx==0.32.5`
- [`jundot/omlx` PR #6564](https://github.com/jundot/omlx/pull/6564) by `dsif2012` (tested at `bd2ef4683fcadd5255edf4e5312b4e484b820b26`; PR head `092a1117b517ba0e306ebccd001a0ff3aac08df3`)
- [`ml-explore/mlx-lm` PR #2203](https://github.com/ml-explore/mlx-lm/pull/2203) by `dsif2012` pinned to exact commit `2c56535e8779e7258127d7ea384af87b9e3cdc21`

## Quick Start

### 1. Clone This Repo & Download Weights

```bash
git clone https://github.com/Guzzlabs-hq/omlx-nemochonk-dual-weight.git
cd omlx-nemochonk-dual-weight

hf download Guzzlabs/NemoChonk-Nano-95B-A7B-Derisked-MLX-MXFP4-MXFP8-MTP \
  --local-dir ./weights/nemochonk-95b-mlx
(cd ./weights/nemochonk-95b-mlx && shasum -a 256 -c SHA256SUMS.weights)
```

### 2. Build the Pinned `oMLX` PR #6564 Environment, Install `mlx-lm`, & Apply Patch

Install `oMLX` **first**, then force-reinstall `mlx-lm` at exact commit `2c56535e8779e7258127d7ea384af87b9e3cdc21` (`--no-deps`) so `oMLX`'s dependency resolver does not overwrite `mlx-lm`:

```bash
python3.12 -m venv ./.venv
source ./.venv/bin/activate
pip install --upgrade pip
pip install "mlx==0.32.5"

# 1. Install jundot/omlx PR #6564 first
git clone https://github.com/jundot/omlx.git /tmp/omlx-pr6564
git -C /tmp/omlx-pr6564 fetch origin pull/6564/head:pr-6564
git -C /tmp/omlx-pr6564 checkout 092a1117b517ba0e306ebccd001a0ff3aac08df3
pip install /tmp/omlx-pr6564

# 2. Install ml-explore/mlx-lm PR #2203 pinned to exact tested commit 2c56535e
git clone https://github.com/ml-explore/mlx-lm.git /tmp/mlx-lm-pr2203
git -C /tmp/mlx-lm-pr2203 fetch origin pull/2203/head:pr-2203
git -C /tmp/mlx-lm-pr2203 checkout 2c56535e8779e7258127d7ea384af87b9e3cdc21
pip install --force-reinstall --no-deps /tmp/mlx-lm-pr2203

# 3. Apply both patches (mlx-lm PR #2203 compat + oMLX dual-weight MXFP4 decode)
OMLX_PY="./.venv/bin/python"
OMLX_SITE_PACKAGES="$("$OMLX_PY" -c 'import omlx, pathlib; print(pathlib.Path(omlx.__file__).resolve().parent.parent)')"
test -n "$OMLX_SITE_PACKAGES" && test -d "$OMLX_SITE_PACKAGES/omlx/patches/nemochonk"
patch -d "$OMLX_SITE_PACKAGES" -p1 < patches/mlx-lm-nemochonk-compat.patch
patch -d "$OMLX_SITE_PACKAGES" -p1 < patches/omlx-nemochonk-dual-weight-mxfp4.patch

# 4. Verify server import, patched model registration, and MTP activation
"$OMLX_PY" -c '
import importlib
import omlx.server
from omlx.patches.nemochonk import apply_nemochonk_patch
from omlx.patches import mlx_lm_mtp
assert apply_nemochonk_patch() is True
mod = importlib.import_module("mlx_lm.models.nemochonk")
assert hasattr(mod, "_GDPDecodeQuantCache"), f"Patch inactive: loaded {mod.__file__}"
assert mlx_lm_mtp.apply_mlx_lm_mtp_patch() is True
print("VERIFY_OK:", mod.__file__)
'
```

### 3. Launch, Smoke Test & Shutdown

```bash
export WEIGHTS_SRC="$(pwd)/weights/nemochonk-95b-mlx"
export OMLX_BIN="$(pwd)/.venv/bin/omlx"
export PORT=8131
./serve.sh
```

In a second terminal:

```bash
./smoke-test.sh
```

Stop with `Ctrl+C` (or `SIGTERM`). `serve.sh` preserves an existing `model_settings.json` unless `OVERWRITE_MODEL_SETTINGS=1` is explicitly set.

## How the Patch Works (Active Decode Byte Budget)

At `824.1 GB/s` measured M5 Ultra copy bandwidth (`863.8 GB/s` read), lazy `MXFP4` (`group_size=32`) decode copies for `T <= 4` reduce active main decode weight reads from **`5.305 → 3.594 GB/tok` (`-32.3%`)**, raising the non-speculative bandwidth ceiling from `155.3 → ~229.3 tok/s` (`+1.69 GiB` wired RAM; `mx.clear_cache()` eliminates lazy-init spikes):

| Component | Baseline (`GB/tok`) | Dual-Weight `C5a` (`GB/tok`) | Env Gate |
|---|---:|---:|---|
| `gdp_big5` (`32L` `q/k/v/o_gate/o`) | `2.024` | `1.043` | `NC_GDP_DECODE_MXFP4=1` |
| `main_moe_routed` (`28L`, `10/512`) | `0.936` | `0.936` | Native `MXFP4` |
| `lm_head` (`262,144 × 3,072`) | `0.830` | `0.830` | Original `MXFP8` (untouched) |
| `moe_shared_experts` (`28L`) + `dense_ffn` (`4L`) | `1.039` | `0.536` | `NC_FFN_DECODE_MXFP4=1` |
| `dsa_attn` (`8L`, indexer `MXFP8`) | `0.237` | `0.122` | `NC_DSA_DECODE_MXFP4=1` |
| `moe_latent` (`28L` `down`/`up`, router BF16/FP32) | `0.224` | `0.112` | `NC_LATENT_DECODE_MXFP4=1` |
| `gdp_other` (`decay`/`beta`) + norms | `0.015` | `0.015` | Untouched |
| **Total Main Active Decode** | **`5.305`** | **`3.594` (`-32.3%`)** | `NC_GDP_MXFP4_MAX_T=4` |
| `mtp_dense` (draft-only) | `0.083` | `0.043` | `NC_MTP_DENSE_MXFP4=1` |

## Known Limitations & Negative Results

- **PR #6564 mixed-length sparse-attention batching bug:** PR #6564 omits an attention mask in the single-token sparse decode step, so batching a short request with a request longer than the indexer `top-k` can read padding tokens. **`serve.sh` defaults to `MAX_CONCURRENCY=1`** to avoid this issue.
- **Cache latency note:** `10K` warm TTFT measured `0.64s` in Step 1 (`--hot-cache-max-size 4GB`) and `1.62s` in Step 2 (`--hot-cache-max-size 2GB`, `10,240` cached tokens); repeat `C5a` runs varied by `±0.4–2.0%` at `T=0` and `±3.5%` at `T=1.0`.
- **Excluded experiments on M5 Ultra:** `PCA-256` draft `lm_head` (`31.87%` variance → `-3.0%` acceptance), full-rank 2-bit/3-bit `_CoarseDraftHead` (within noise vs `1.034 ms` full `MXFP8` `lm_head`), `MTP d=2` (`-17.8%` prose due to `T=3` MoE gather cliff), `NC_DRAFT_TEMP_SCALE=0.85` (within noise at `d=1`), and `turboquant affine8` KV (within noise).

## Credits & License

- **PR #6564 & `mlx-lm` PR #2203 Author:** `dsif2012`
- **Upstream Frameworks:** [jundot/omlx](https://github.com/jundot/omlx), Apple [MLX](https://github.com/ml-explore/mlx), [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm)
- **Dual-Weight Concept Inspiration:** [MiaAI-Lab](https://huggingface.co/Mia-AiLab)
- **Patch, Launcher & Measurements:** Guzzlabs — `serve.sh`, `smoke-test.sh`, and `patches/omlx-nemochonk-dual-weight-mxfp4.patch` under Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)); `patches/mlx-lm-nemochonk-compat.patch` under MIT ([`LICENSE-MIT`](LICENSE-MIT), derived from Apple [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm))
