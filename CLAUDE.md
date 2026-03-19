# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OpenAI's **Parameter Golf** challenge: train the best language model that fits in a **16MB artifact** (code + int8-zlib-compressed weights) and trains in **under 10 minutes on 8xH100s**. Evaluated by **bits-per-byte (BPB)** on the FineWeb validation set using a tokenizer-agnostic metric.

## Key Commands

### Data Download
```bash
# Default: full val + 80 train shards (~8B tokens), sp1024 tokenizer
python3 data/cached_challenge_fineweb.py --variant sp1024

# Smaller subset for iteration
python3 data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1
```

### Training (CUDA, single GPU)
```bash
RUN_ID=my_run \
torchrun --standalone --nproc_per_node=1 train_gpt.py
```

### Training (CUDA, multi-GPU)
```bash
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

### Training (Apple Silicon / MLX)
```bash
RUN_ID=mlx_smoke ITERATIONS=200 TRAIN_BATCH_TOKENS=8192 VAL_LOSS_EVERY=0 VAL_BATCH_SIZE=8192 \
python3 train_gpt_mlx.py
```

### Environment Setup (Mac)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install mlx numpy sentencepiece huggingface-hub datasets tqdm
```

### Environment Setup (CUDA)
```bash
pip install -r requirements.txt
```

## Configuration

All hyperparameters are controlled via **environment variables** (no CLI flags). Key ones:

| Variable | Default | Purpose |
|---|---|---|
| `DATA_PATH` | `./data/datasets/fineweb10B_sp1024` | Shard directory |
| `TOKENIZER_PATH` | `./data/tokenizers/fineweb_1024_bpe.model` | SentencePiece model |
| `VOCAB_SIZE` | 1024 | Must match tokenizer |
| `NUM_LAYERS` | 9 | Transformer depth |
| `MODEL_DIM` | 512 | Hidden dimension |
| `NUM_HEADS` / `NUM_KV_HEADS` | 8 / 4 | GQA attention config |
| `ITERATIONS` | 20000 | Training steps |
| `MAX_WALLCLOCK_SECONDS` | 600 | 10-min cap (set 0 to disable) |
| `VAL_LOSS_EVERY` | 1000 | Periodic val frequency (0 = final only) |
| `TRAIN_BATCH_TOKENS` | 524288 | Global batch size in tokens |
| `TRAIN_SEQ_LEN` | 1024 | Sequence length |

## Architecture

### Single-file design
Both `train_gpt.py` (PyTorch/CUDA) and `train_gpt_mlx.py` (Apple MLX) are self-contained: model definition, data loading, training loop, quantization, and evaluation all in one file. Hard limit: **1500 lines each**.

### Model (GPT class)
- Transformer with **U-Net-style skip connections**: first half = encoder layers (stores skip activations), second half = decoder layers (consumes them in reverse)
- `CastedLinear`: weights stored fp32, cast to bf16 at matmul time
- RoPE positional encoding, GQA (grouped query attention), RMSNorm
- `relu²` MLP (relu then square)
- Logit soft-capping via `softcap * tanh(logits / softcap)`
- Tied embeddings by default (tok_emb weight reused as lm_head)

### Optimizer split
- **Muon** (Newton-Schulz orthogonalization) for 2D matrix params in transformer blocks
- **Adam** for embeddings, lm_head, and all scalar/vector params (scales, gains, skip_weights)
- Warmdown + warmup LR schedules with per-group base LRs

### Distributed training
- Uses `torchrun` with NCCL backend and `DistributedDataParallel`
- `grad_accum_steps = 8 // world_size` keeps effective batch size constant
- `DistributedTokenLoader` splits contiguous token chunks across ranks

### Post-training quantization & artifact size
- Int8 quantization with per-row scales for 2D tensors, per-tensor for vectors
- Small tensors (<=65536 elements) kept as fp16 passthrough
- Final artifact = `len(train_gpt.py)` + `len(zlib(int8_state_dict))` — must be < **16,000,000 bytes**
- Dequantization restores to original dtype for evaluation

### Evaluation metric
- **BPB** (bits per byte): tokenizer-agnostic compression metric
- Computed from cross-entropy loss, converted to bits, scaled by tokens-per-byte ratio
- Uses SentencePiece lookup tables to count UTF-8 bytes per token
- Validation always runs on the fixed first-50k-document FineWeb split

### Data format
- Binary shards with 256-int header (magic=20240520, version=1, ntokens)
- Tokens stored as uint16
- `TokenStream` reads shards sequentially and wraps around

## Submission Structure

Records go in `records/track_10min_16mb/` (leaderboard) or `records/track_non_record_16mb/` (non-record). Each submission folder must contain:
- `train_gpt.py` — must compile and run standalone from the records folder
- `submission.json` — author, val_bpb, bytes_total, etc.
- `train.log` — auto-generated training log
- `README.md` — explanation of approach

New SOTA must beat existing by >= 0.005 nats at p < 0.01.

---

## iP-VAE Integration Plan

### Context

**iP-VAE insight**: The "Brain-like Variational Inference" paper (Vafaii et al., NeurIPS 2025) shows that iterative gradient-based inference with shared decoder weights can replace dedicated encoder networks, achieving 25x parameter reduction while matching or exceeding amortized encoder quality. The key ideas — weight-tied iterative refinement, sparse latent codes, and natural gradient dynamics — map directly onto the parameter-constrained SLM setting.

### Strategy Overview: Three Synergistic Modifications

1. **Depth Recurrence via Iterative Refinement** (Primary — largest BPB impact)
2. **Latent Bottleneck with Iterative Posterior at U-Net Midpoint** (Secondary)
3. **Sparse Dictionary Token Embeddings** (Tertiary — artifact size reduction)

### Strategy 1: Depth Recurrence via Iterative Refinement

**Motivation**: iP-VAE's core principle: T iterations of shared-weight computation can match or exceed T independent layers. Currently, 9 unique transformer blocks consume ~16.2M of the ~17M parameter budget. By using 3 unique blocks iterated 3x each, we free ~10.8M parameters, which can be reinvested into increased model width.

**Current architecture (9 unique blocks, 512 dim):**
```
Embed → [B0 B1 B2 B3] → skip → [B4 B5 B6 B7 B8] → Norm → LM_Head
         encoder (4)              decoder (5)
```

**Proposed architecture (3 unique blocks × 3 iterations, 768 dim):**
```
Embed → [B0 B1 B2]×iter1 → [B0 B1 B2]×iter2 → skip → [B0 B1 B2]×iter3 → Norm → LM_Head
         shared encoder        shared mid              shared decoder
```

Or more precisely, maintaining the U-Net structure with a refinement loop:
```
For t in range(T):  # T=3 iterations
    x = encoder_blocks(x, x0)    # 1-2 unique blocks
    skips[t] = x
    x = decoder_blocks(x, x0)    # 1-2 unique blocks, consume skips from prior iteration
```

**Parameter Budget Analysis:**

| Config | Blocks | Dim | Block Params | Embed Params | Total |
|--------|--------|-----|-------------|-------------|-------|
| Current | 9 unique | 512 | ~16.2M | ~0.5M | ~17M |
| Recurrent | 3 unique | 768 | ~12.4M | ~0.8M | ~13.5M |
| Recurrent | 4 unique | 704 | ~13.2M | ~0.7M | ~14.2M |

**Key insight**: With 3 shared blocks at 768 dim, effective depth = 9 (same as current) but each token representation has 50% more capacity. The model "thinks" for T=3 steps with the same weights, refining representations iteratively — exactly the iP-VAE paradigm applied to autoregressive LM.

**Implementation Details:**
- **Learnable iteration-specific scales**: Each iteration t gets its own `attn_scale_t` and `mlp_scale_t` (tiny overhead, ~3×768×2 = 4.6K params per block). These allow the shared blocks to behave differently at each iteration.
- **Iteration embedding**: Add a small learned iteration embedding `iter_emb[t]` (768-dim, 3 vectors = 2.3K params) that is added to `x0` before each iteration pass, giving the shared blocks a signal for which refinement step they're in.
- **Skip connections**: Accumulate skips from the encoder pass of iteration t, consume them in the decoder pass of iteration t+1. This creates cross-iteration information flow analogous to iP-VAE's gradient-driven state refinement.
- **Detach between iterations** (optional): Following iP-VAE's approach of detaching inference state between outer iterations, we could optionally detach gradients between iterations to reduce memory and stabilize training. However, for LM training with CE loss (not VAE ELBO), full backprop through all iterations is likely better — test both.

**Risk Mitigation:**
- **Gradient pathology**: Deep weight-tied networks can suffer from gradient issues. Mitigate with: (a) the existing `resid_mix` that blends current state with initial embedding `x0`, (b) the iteration-specific scale parameters, (c) RMSNorm before each sub-layer.
- **Compilation overhead**: `torch.compile` with loops may generate suboptimal kernels. Test with `fullgraph=False` if needed, or unroll the loop explicitly.
- **Training speed**: 3 unique blocks × 3 iterations has the same FLOPs as 9 unique blocks. No training time regression.

### Strategy 2: Latent Bottleneck with Iterative Posterior

**Motivation**: iP-VAE shows that a simple linear dictionary Phi, combined with iterative inference, can capture complex data distributions. At the U-Net midpoint (between encoder and decoder passes), we can insert a compact latent bottleneck that:
1. Compresses the sequence representation through a low-dimensional latent space
2. Regularizes via KL divergence (implicit data augmentation, better generalization)
3. Uses iterative inference instead of an amortized encoder (parameter-free "encoding")

**Bottleneck inserted at the midpoint of the recurrent loop:**
```
encoder_blocks(x) → project_down(x) → iterative_refine(z, T_inner=4) → project_up(z) → decoder_blocks
                     768 → 256          4 steps of gradient refinement     256 → 768
```

**Iterative inference at the bottleneck (per-position):**
```python
# Initialize from learned prior (like iP-VAE's u_init)
z = z_prior.expand(batch, seq_len, -1)  # [B, S, latent_dim]

for t in range(T_inner):
    # Reconstruction gradient: how should z change to better predict x_encoded?
    x_hat = Phi @ z          # [B, S, model_dim] — linear dictionary decode
    error = x_encoded - x_hat
    grad_recon = Phi.T @ error  # project error back to latent space

    # KL gradient: pull z toward prior
    grad_kl = z - z_prior

    # Natural gradient step (learnable step size, like iP-VAE's log_lr)
    z = z + step_size * (grad_recon - beta * grad_kl)
```

**After refinement:** The refined `z` is projected back up to model_dim and added as a residual to the decoder input.

**Parameter Cost:**

| Component | Shape | Params |
|-----------|-------|--------|
| Phi (dictionary) | 768 × 256 | 196K |
| z_prior | 256 | 256 |
| step_size (log_lr) | 1 | 1 |
| beta (KL weight) | 1 | 1 |
| **Total** | | **~196K** |

This is <1.5% of the total parameter budget — negligible overhead for a potentially significant regularization benefit.

**Loss Function:**
```python
loss = CE_loss + beta_schedule(step) * KL_divergence(z, z_prior)
```
- `beta_schedule`: Anneal from 0 to target beta over first 10% of training (following iP-VAE)
- KL computed analytically assuming Gaussian posterior around the refined z
- Implement as a togglable feature (`USE_LATENT_BOTTLENECK=1` env var) and A/B test

### Strategy 3: Sparse Dictionary Token Embeddings

Replace the dense embedding table with dictionary learning:
```python
D = nn.Parameter(torch.randn(K, model_dim))  # K=128 basis vectors, each 768-dim
codes = nn.Parameter(torch.zeros(vocab_size, K))  # 1024 × 128 = 131K params
```

| Config | Params |
|--------|--------|
| Dense embedding (768 dim) | 786K |
| Dictionary (K=128, S=16) | 128×768 + 1024×128 = 229K |
| **Savings** | ~557K (71% reduction) |

**Recommendation**: Implement this only if we explore larger vocabularies (4096+). For vocab_size=1024, the current tied embedding is already efficient.

### Development Environment

**Compute**: M3 Ultra Mac Studio, 80-core GPU, 512GB unified memory
**Framework for iteration**: MLX (`train_gpt_mlx.py`) — primary development target
**Final validation**: CUDA (`train_gpt.py`) on rented H100s for submission timing

All changes are made directly in this repo (already a fork). No sub-forks needed.

### Implementation Phases

**Phase 1: Depth Recurrence**
1. Modify `train_gpt_mlx.py` (primary dev file on M3 Ultra):
   - `GPT.__init__`: Create `N_unique` blocks instead of `num_layers`, add iteration-specific scale params and iteration embeddings
   - `GPT.forward`: Implement the recurrent loop with T iterations over shared blocks, maintaining skip connection semantics
   - Add env vars: `N_UNIQUE_BLOCKS=3`, `N_ITERATIONS=3`, `ITER_EMBED=1`
2. Adjust hyperparameters for M3 Ultra iteration:
   - Increase `MODEL_DIM` to 704-768, keep total params under 16MB after int8+zlib
   - Use `TRAIN_BATCH_TOKENS=8192-32768` (MLX on M3 Ultra can handle larger batches)
   - `ITERATIONS=500-2000` for fast iteration loops, `VAL_LOSS_EVERY=100` for frequent feedback
3. Validate convergence: Compare loss curves of recurrent-3×3-dim768 vs baseline-9×dim512 over 500 steps
4. Port to `train_gpt.py` once MLX variant is validated

**Phase 2: Latent Bottleneck** (conditional on Phase 1 results)
1. Add `LatentBottleneck` module with iterative inference loop in `train_gpt_mlx.py`
2. Integrate at midpoint of the recurrent GPT forward pass
3. Add KL loss with beta annealing schedule
4. Tune T_inner (inner refinement steps): 2-8, trading compute for quality
5. A/B test on M3 Ultra with and without bottleneck

**Phase 3: Optimization & Submission**
1. Hyperparameter sweep on M3 Ultra: model_dim, n_unique_blocks, n_iterations, learning rates
2. Port final config to `train_gpt.py` (CUDA variant)
3. Rent 8xH100 for final timing validation and submission runs
4. Quantization-aware tuning: Verify int8+zlib artifact size and roundtrip quality
5. Prepare submission: train.log, submission.json, README.md

### Expected Impact

| Modification | BPB Impact (estimated) | Params | Artifact Size |
|-------------|----------------------|--------|---------------|
| Baseline | 1.2244 | 17.06M | ~15.8MB |
| +Depth Recurrence (3×3, dim=768) | ~1.200-1.210 | ~13.5M | ~12.5MB |
| +Latent Bottleneck | ~1.195-1.205 | ~13.7M | ~12.7MB |
| +Increased depth (4×3, dim=704) | ~1.190-1.200 | ~14.2M | ~13.1MB |

### Verification

1. **Local (M3 Ultra)**: Run `train_gpt_mlx.py` with 500-2000 iterations, compare train/val loss curves between baseline and recurrent configs
2. **Artifact size**: Verify `len(code) + len(zlib(int8_state_dict)) < 16,000,000`
3. **Reproducibility**: Run 3+ seeds, verify BPB variance < 0.005
4. **Training time** (on rented 8xH100): Confirm < 10 min (same FLOPs as baseline)
5. **Quantization roundtrip**: Verify int8+zlib → dequantize → eval gives < 0.01 BPB degradation
