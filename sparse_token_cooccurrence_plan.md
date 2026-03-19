# Sparse Token Co-occurrence for Parameter Golf
## Implementation Plan for Claude Code

### Overview

This plan modifies OpenAI's parameter-golf baseline (`train_gpt.py`) to add a sparse token co-occurrence structure inspired by the sTabNet paper. The goal: improve bits-per-byte (val_bpb) under the 16MB compressed artifact limit by giving the model a structural prior about which vocabulary tokens compose into the same words.

The baseline uses a 1024-token BPE vocabulary with tied embeddings (the same 1024×512 matrix serves as both the input embedding and the output logit projection). With such a tiny vocabulary, tokens are very short character fragments (often 1-3 characters). The model must learn from scratch that "qu" + "ick" + "ly" compose into "quickly." We inject this compositional knowledge into the architecture via a sparse connectivity mask derived from corpus bigram statistics.

---

### Source Code Locations

**Parameter-golf repo** (fork from `openai/parameter-golf`):
- `train_gpt.py` — the single training script containing the full model, optimizer, data loader, quantization, and training loop (1127 lines)
- `data/cached_challenge_fineweb.py` — downloads tokenized FineWeb shards and the SentencePiece tokenizer
- `data/tokenizers/fineweb_1024_bpe.model` — the 1024-token SentencePiece BPE tokenizer (downloaded by the data script)
- `data/datasets/fineweb10B_sp1024/` — tokenized training/validation shards as `.bin` files (uint16 token IDs)

**sTabNet repo** (`Tabular-Research-Group/sTabNet`):
- `sTabNet/sTabAlgo.py` — Node2Vec random walk implementation (64 lines)
- `sTabNet/tf_layer.py` — TensorFlow `LinearGO` sparse layer and `attention` layer (184 lines)
- `sTabNet/tools.py` — `generate_feature_graph()`, `get_paths()`, `mapping_rw()` functions

**Key constraint**: Everything must live inside `train_gpt.py`. The compressed model + code must fit in 16MB. Training must complete in under 10 minutes on 8×H100s.

---

### Architecture of the Baseline Model

The baseline GPT model (`class GPT` at line 648 of `train_gpt.py`) is:

```
tok_emb: nn.Embedding(1024, 512)     # 524,288 params — shared input/output
blocks: 9 × Block                     # each block has:
  ├── CausalSelfAttention              #   Q/K/V projections + output proj
  │   ├── c_q: Linear(512, 512)        #   262,144 params
  │   ├── c_k: Linear(512, 256)        #   131,072 params (4 KV heads)
  │   ├── c_v: Linear(512, 256)        #   131,072 params
  │   └── proj: Linear(512, 512)       #   262,144 params
  └── MLP (relu² activation)
      ├── fc: Linear(512, 1024)        #   524,288 params (2× expansion)
      └── proj: Linear(1024, 512)      #   524,288 params
final_norm: RMSNorm
lm_head: None (tied to tok_emb)        # output logits = hidden @ tok_emb.weight.T
```

The forward pass (line 700):
1. `x = tok_emb(input_ids)` — lookup embedding for each token in the sequence
2. `x = rms_norm(x)` — normalize
3. Run through 9 transformer blocks (encoder-decoder split with U-Net skip connections)
4. `x = final_norm(x)` — final normalization
5. `logits = F.linear(x, tok_emb.weight)` — project to vocab logits via tied embedding
6. `loss = cross_entropy(softcap(logits), targets)` — with logit soft-capping at 30.0

Total ~4.4M parameters. Compresses to ~4.6MB int8+zlib. Achieves val_bpb ≈ 1.2244.

---

### The Modification: Sparse Token Family Output Layer

#### Concept

Replace the direct tied-embedding output projection with a two-stage sparse→dense pathway:

```
BASELINE:
  hidden (512-dim) → tied matmul with tok_emb.weight → 1024 logits

MODIFIED:
  hidden (512-dim) → sparse "family" layer → K family activations → dense → 1024 logits
```

The sparse layer's connectivity is defined by a pre-computed binary mask derived from token bigram co-occurrence in the training corpus. Tokens that frequently appear adjacent in text (composing into the same words) are grouped into "families." Each family neuron only connects to its member tokens' output dimensions.

#### Why This Should Help

1. **Free structural prior**: The bigram co-occurrence mask encodes which tokens compose into words. This is information the baseline model must learn from gradient updates; we inject it at architecture definition time for zero parameter cost.

2. **Better gradient flow for rare compositions**: In the baseline, predicting a rare token requires updating a full 512-dim row of the shared embedding. With the sparse family layer, rare tokens that belong to common word families share gradient signal through their family neuron.

3. **Parameter reallocation**: If the sparse output path uses fewer total parameters than the dense tied projection, we can reinvest the savings into wider/deeper transformer blocks.

---

### Step-by-Step Implementation

#### PHASE 1: Bigram Co-occurrence Analysis (offline, run once)

**Task**: Scan tokenized training data to build a token-token co-occurrence graph, then extract sparse connectivity via random walks.

**Create a new script**: `build_token_graph.py`

```python
"""
Scan tokenized FineWeb shards to build a token bigram co-occurrence graph
and extract sparse connectivity masks via Node2Vec random walks.

Usage:
    python build_token_graph.py \
        --data-dir ./data/datasets/fineweb10B_sp1024 \
        --vocab-size 1024 \
        --num-shards 5 \
        --walks-per-node 3 \
        --walk-length 5 \
        --threshold 0.01 \
        --output token_families.npz

Output: a .npz file containing:
    - cooccurrence: (1024, 1024) float32 — normalized bigram probabilities
    - adjacency: (1024, 1024) int8 — thresholded binary graph
    - walk_mask: (1024, K) int8 — sparse binary mask A, where K = vocab_size * walks_per_node
    - graph_stats: metadata dict
"""
```

**Implementation steps**:

1. **Load a few training shards** (5 shards = 500M tokens is plenty for stable bigram stats):
   ```python
   # Reuse the shard loading from train_gpt.py
   header_bytes = 256 * np.dtype("<i4").itemsize
   token_bytes = np.dtype("<u2").itemsize
   header = np.fromfile(file, dtype="<i4", count=256)
   num_tokens = int(header[2])
   tokens = np.fromfile(file, dtype="<u2", count=num_tokens, offset=header_bytes)
   ```

2. **Count bigrams** — for every consecutive pair (tokens[i], tokens[i+1]), increment a 1024×1024 count matrix:
   ```python
   bigram_counts = np.zeros((vocab_size, vocab_size), dtype=np.int64)
   for shard in shards:
       tokens = load_shard(shard)
       for i in range(len(tokens) - 1):
           bigram_counts[tokens[i], tokens[i+1]] += 1
   ```

3. **Normalize to transition probabilities**: Divide each row by its sum. This gives P(next_token | current_token).

4. **Build adjacency graph**: Threshold the transition probability matrix. If P(j|i) > threshold (e.g., 0.01 meaning token j follows token i more than 1% of the time), set adjacency[i][j] = 1.
   ```python
   row_sums = bigram_counts.sum(axis=1, keepdims=True).clip(min=1)
   transition_probs = bigram_counts / row_sums
   adjacency = ((transition_probs > threshold) | (transition_probs.T > threshold)).astype(np.int8)
   np.fill_diagonal(adjacency, 0)
   ```

5. **Build NetworkX graph and run Node2Vec random walks** (adapted from sTabNet's `sTabAlgo.py`):
   ```python
   import networkx as nx

   G = nx.Graph(adjacency)

   def random_walk(graph, node, steps=5, p=1.0, q=1.0):
       """Node2Vec biased random walk. Identical to sTabNet/sTabAlgo.py lines 4-35."""
       if nx.is_isolate(graph, node):
           return [node]
       rw = [node]
       current = node
       for _ in range(steps):
           neighbors = list(graph.neighbors(current))
           if not neighbors:
               break
           weights = []
           for neigh in neighbors:
               if neigh == rw[-1]:
                   weights.append(1.0 / p)
               elif len(rw) >= 2 and graph.has_edge(neigh, rw[-2]):
                   weights.append(1.0)
               else:
                   weights.append(1.0 / q)
           total = sum(weights)
           probs = [w / total for w in weights]
           current = np.random.choice(neighbors, p=probs)
           rw.append(current)
       return rw

   # Generate walks
   all_walks = []
   for node in range(vocab_size):
       for _ in range(walks_per_node):
           all_walks.append(random_walk(G, node, steps=walk_length))
   ```

6. **Build the sparse mask A** (adapted from sTabNet's `mapping_rw()`):
   ```python
   K = len(all_walks)  # = vocab_size * walks_per_node
   A = np.zeros((vocab_size, K), dtype=np.int8)
   for walk_idx, walk in enumerate(all_walks):
       for token_id in walk:
           A[token_id, walk_idx] = 1
   ```

7. **Save outputs**:
   ```python
   np.savez_compressed('token_families.npz',
       cooccurrence=transition_probs.astype(np.float32),
       adjacency=adjacency,
       walk_mask=A,
       vocab_size=vocab_size,
       walks_per_node=walks_per_node,
       walk_length=walk_length,
       threshold=threshold,
       num_walks=K,
       sparsity=1.0 - A.sum() / A.size
   )
   ```

**Expected output**: With vocab_size=1024 and 3 walks of length 5, K=3072 walk-families. Each walk visits ~6 tokens (start + 5 steps), so A has roughly 3072 × 6 = 18,432 nonzeros out of 1024 × 3072 = 3,145,728 entries → ~99.4% sparse.

**Key hyperparameters to explore**:
- `walks_per_node`: 1, 3, 5 — more walks = more families = more parameters but finer granularity
- `walk_length`: 3, 5, 7 — longer walks = larger families = more token mixing per neuron
- `threshold`: 0.005, 0.01, 0.02 — lower = denser graph = more connections
- `p` and `q` (Node2Vec parameters): p=1, q=1 (unbiased) vs p=0.5, q=2.0 (more local) vs p=2.0, q=0.5 (more exploratory)

---

#### PHASE 2: Embed the Mask in train_gpt.py

The sparse mask A must be embedded directly in `train_gpt.py` because the challenge requires a self-contained artifact (no external files during evaluation). The mask is small enough to store inline.

**Option A — Store as compressed bytes in the script**:
```python
import base64, zlib
# A is (1024, 3072) binary → 3,145,728 bits → ~393KB uncompressed
# At 99.4% sparse, zlib should compress this to a few KB
WALK_MASK_B64 = "eJztwQEN..."  # base64(zlib(A.tobytes()))

def load_walk_mask():
    raw = zlib.decompress(base64.b64decode(WALK_MASK_B64))
    return np.frombuffer(raw, dtype=np.int8).reshape(1024, -1)
```

At ~99.4% sparsity, the compressed representation should be 2-5KB of base64 text added to the script.

**Option B — Store as sparse indices (COO format)**:
```python
# Store only the nonzero positions
rows, cols = np.where(A == 1)
# ~18,432 entries, each needing 11 bits (row) + 12 bits (col) ≈ 3 bytes
# Total: ~55KB uncompressed, ~5-10KB compressed
WALK_INDICES = "..."  # compressed (rows, cols) arrays
```

**Option C — Regenerate deterministically at startup**:
```python
# If we fix the random seed and the bigram statistics are deterministic from the
# training data, we can regenerate the walks at model init time.
# This costs ~0 bytes in the artifact but adds ~1-2 seconds to startup.
# HOWEVER: this requires access to training data at eval time, which is FORBIDDEN
# by challenge rules. So this option is only valid if we hardcode the bigram
# counts (which are small: 1024×1024 × 4 bytes = 4MB uncompressed, too large).
```

**Recommendation**: Use Option A (compressed base64 blob). The code size impact is minimal (a few KB), and it's self-contained.

---

#### PHASE 3: Implement the Sparse Output Layer in PyTorch

Add a new module to `train_gpt.py` after the existing `MLP` class (around line 618):

```python
class SparseTokenFamilyHead(nn.Module):
    """
    Sparse output projection inspired by sTabNet's LinearGO layer.

    Instead of a dense (model_dim → vocab_size) projection, this uses:
      1. A dense (model_dim → family_dim) projection to "family" activations
      2. A sparse (family_dim → vocab_size) projection masked by the walk matrix A

    The mask A encodes token co-occurrence families: A[token_i, family_j] = 1
    means token_i participates in family_j. This is the sTabNet Hadamard product:
        output = (W ⊙ A) @ family_activations + bias

    Unlike sTabNet which uses tf.SparseTensor, we use dense storage with a
    registered buffer for the mask and apply it via element-wise multiply,
    which is compatible with torch.compile and the existing quantization pipeline.
    """
    def __init__(self, model_dim: int, vocab_size: int, num_families: int, walk_mask: np.ndarray):
        super().__init__()
        # Dense projection from model hidden dim to family space
        self.to_families = CastedLinear(model_dim, num_families, bias=False)

        # Sparse projection from family space to vocab logits
        # Weight matrix is (vocab_size, num_families), masked by A
        self.vocab_proj = CastedLinear(num_families, vocab_size, bias=False)

        # Register the binary mask as a non-trainable buffer
        # Shape: (vocab_size, num_families) — same as vocab_proj.weight
        mask_tensor = torch.tensor(walk_mask, dtype=torch.float32)  # (vocab_size, num_families)
        self.register_buffer('walk_mask', mask_tensor)

        # Zero-init the output projection (same pattern as baseline)
        self.vocab_proj._zero_init = True

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch*seq, model_dim)
        families = self.to_families(x)          # (batch*seq, num_families)
        families = torch.relu(families)          # nonlinearity in family space

        # Apply the sparse mask: zero out weights not in walk families
        # This is the sTabNet Hadamard product: (W ⊙ A)
        masked_weight = self.vocab_proj.weight * self.walk_mask  # (vocab_size, num_families)
        logits = F.linear(families, masked_weight.to(x.dtype))  # (batch*seq, vocab_size)
        return logits
```

**Important implementation notes**:

1. **The mask is applied at forward time, not stored as a sparse tensor.** This is because `torch.compile(fullgraph=True)` (used at line 843) doesn't support `torch.sparse` operations well. Dense storage with masking is compatible.

2. **The mask does NOT participate in gradients.** It's a `register_buffer`, not a `Parameter`. During backprop, gradients flow only through the unmasked weights. Masked positions have zero gradient because they're multiplied by zero in the forward pass.

3. **The mask does survive quantization.** The `quantize_state_dict_int8()` function (line 342) processes all tensors in the state dict. Buffers registered with `register_buffer` are included in `state_dict()` by default. The mask is int8-valued (0s and 1s) and non-floating-point, so it goes through the `passthrough` path (line 367) unchanged.

---

#### PHASE 4: Modify the GPT Class

Modify the `GPT.__init__()` method (line 648) to accept and use the sparse head:

```python
class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        model_dim: int,
        num_heads: int,
        num_kv_heads: int,
        mlp_mult: int,
        tie_embeddings: bool,
        tied_embed_init_std: float,
        logit_softcap: float,
        rope_base: float,
        qk_gain_init: float,
        walk_mask: np.ndarray | None = None,  # NEW PARAMETER
    ):
        super().__init__()
        # ... existing init code ...

        self.use_sparse_head = walk_mask is not None
        if self.use_sparse_head:
            num_families = walk_mask.shape[1]
            self.sparse_head = SparseTokenFamilyHead(
                model_dim, vocab_size, num_families, walk_mask
            )
            self.lm_head = None
            # When using sparse head, tok_emb is input-only (not tied)
            self.tie_embeddings = False
        else:
            # ... existing tied/untied logic ...
```

Modify the `GPT.forward()` method (line 700) to use the sparse head for output:

```python
    def forward(self, input_ids: Tensor, target_ids: Tensor) -> Tensor:
        x = self.tok_emb(input_ids)
        x = F.rms_norm(x, (x.size(-1),))
        x0 = x
        skips: list[Tensor] = []

        for i in range(self.num_encoder_layers):
            x = self.blocks[i](x, x0)
            skips.append(x)
        for i in range(self.num_decoder_layers):
            if skips:
                x = x + self.skip_weights[i].to(dtype=x.dtype)[None, None, :] * skips.pop()
            x = self.blocks[self.num_encoder_layers + i](x, x0)

        x = self.final_norm(x).reshape(-1, x.size(-1))
        targets = target_ids.reshape(-1)

        # NEW: Use sparse head if available
        if self.use_sparse_head:
            logits_proj = self.sparse_head(x)
        elif self.tie_embeddings:
            logits_proj = F.linear(x, self.tok_emb.weight)
        else:
            logits_proj = self.lm_head(x)

        logits = self.logit_softcap * torch.tanh(logits_proj / self.logit_softcap)
        return F.cross_entropy(logits.float(), targets, reduction="mean")
```

---

#### PHASE 5: Modify the Optimizer Setup

The sparse head introduces new parameters that need optimizer assignment. Modify the optimizer setup section (around line 846):

```python
# After building block_named_params, matrix_params, scalar_params...

if base_model.use_sparse_head:
    # The sparse head has two linear layers: to_families and vocab_proj
    # Both are 2D matrices → use Muon optimizer like other matrix params
    sparse_head_matrix_params = [
        p for name, p in base_model.sparse_head.named_parameters()
        if p.ndim == 2
    ]
    matrix_params.extend(sparse_head_matrix_params)

    # Input embedding is no longer tied — use EMBED_LR
    token_lr = args.embed_lr  # not tied_embed_lr
```

---

#### PHASE 6: Parameter Budget Analysis

Calculate whether the sparse head fits within 16MB after int8+zlib compression.

**Baseline parameter budget**:
- tok_emb: 1024 × 512 = 524,288 params (tied, so this also covers output)
- 9 blocks: ~3.9M params
- Total: ~4.4M params → ~4.6MB compressed

**With sparse head (3 walks/node, length 5, K=3072 families)**:
- tok_emb: 1024 × 512 = 524,288 params (input only, no longer tied)
- to_families: 512 × 3072 = 1,572,864 params
- vocab_proj: 3072 × 1024 = 3,145,728 params (but ~99.4% are masked to zero)
  - Effective nonzero params: ~18,432 weights
  - BUT the full weight matrix is stored and masked at runtime
  - After int8 quantization: the zero weights quantize to int8 zero, which compresses extremely well under zlib
- walk_mask buffer: 1024 × 3072 = 3,145,728 int8 values, ~99.4% zero → compresses to ~5-10KB

**Cost of the sparse head**: The to_families layer adds 1.57M params. The vocab_proj adds 3.15M params in storage but most compress to near-zero. The mask buffer compresses to nearly nothing. Net cost after zlib: roughly +1.6MB.

**Savings from untying embeddings**: When tied, the embedding is 512×1024 serving double duty. When untied, we still need the 512×1024 input embedding, but we no longer need the implicit output projection (since the sparse head replaces it). Net savings: 0 (the input embedding stays the same size).

**Budget check**: 4.6MB (baseline) + 1.6MB (sparse head) ≈ 6.2MB. Well under 16MB. This leaves headroom to potentially add an extra transformer block or increase model_dim.

**Alternative: Reduce K to save parameters**. With 1 walk/node (K=1024), to_families becomes 512×1024=524K params — same as the original tied embedding. This is the minimal-overhead version.

---

#### PHASE 7: Hyperparameter Exploration Plan

Run these experiments in order, on 1×H100 first for fast iteration:

**Experiment 1 — Minimal sparse head (K=1024, 1 walk/node)**:
```bash
# Generates mask with 1 walk per token, length 5
# K = 1024, so to_families is 512×1024 (same param count as tied embed)
RUN_ID=sparse_k1024 ITERATIONS=5000 MAX_WALLCLOCK_SECONDS=300 \
torchrun --standalone --nproc_per_node=1 train_gpt.py
```
Compare val_bpb against baseline. If improved, the structural prior is helping.

**Experiment 2 — Medium sparse head (K=3072, 3 walks/node)**:
```bash
RUN_ID=sparse_k3072 ITERATIONS=5000 MAX_WALLCLOCK_SECONDS=300 \
torchrun --standalone --nproc_per_node=1 train_gpt.py
```
More families = finer granularity, but more params.

**Experiment 3 — Vary the bigram threshold**:
Test threshold values of 0.005, 0.01, 0.02, 0.05. Lower threshold = denser graph = each family includes more tokens = more parameter sharing. Higher threshold = sparser graph = more specialized families.

**Experiment 4 — Node2Vec p/q sweep**:
- p=1, q=1 (standard random walk)
- p=0.5, q=2.0 (favor local/BFS-like exploration — tokens that directly co-occur)
- p=2.0, q=0.5 (favor exploration/DFS-like — longer compositional chains)

**Experiment 5 — Reinvest parameter savings**:
If the sparse head saves parameters vs. baseline, try:
- Increase `model_dim` from 512 to 576 or 640
- Add a 10th transformer block
- Increase `mlp_mult` from 2 to 3

**Experiment 6 — Combine with tied embeddings (hybrid)**:
Instead of fully replacing the tied output, add the sparse head as a residual:
```python
if self.tie_embeddings:
    base_logits = F.linear(x, tok_emb.weight)
if self.use_sparse_head:
    sparse_logits = self.sparse_head(x)
logits_proj = base_logits + sparse_logits  # combine both signals
```
This lets the model use both the direct token embedding and the family structure.

---

#### PHASE 8: Full 8×H100 Submission Run

Once the best configuration is identified:

```bash
RUN_ID=sparse_submission \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

Verify:
1. `val_bpb` beats 1.2244 (baseline)
2. Total artifact size (code + int8+zlib model) < 16,000,000 bytes
3. Training completes in < 10 minutes wall-clock
4. The int8+zlib roundtrip validation shows minimal degradation

---

### Key Risks and Mitigations

**Risk 1: torch.compile doesn't handle the mask multiplication efficiently.**
Mitigation: The mask is a registered buffer (constant after init). `torch.compile` should treat `self.walk_mask` as a constant and fuse the multiply. If not, pre-compute the masked weight matrix once per forward call outside the autocast context.

**Risk 2: The sparse head adds too many parameters, blowing the 16MB budget.**
Mitigation: Start with K=1024 (1 walk/node). If that works, the param count is identical to baseline. Only increase K if there's headroom.

**Risk 3: The bigram co-occurrence graph is too sparse (many isolated tokens).**
Mitigation: With 1024 tokens trained on 8B tokens of FineWeb, every token has been seen in context with many others. The threshold of 0.01 should produce a well-connected graph. For truly isolated tokens (extremely rare), the random walk returns just that token (the sTabNet code handles this at sTabAlgo.py line 10-11), so they get their own family neuron — equivalent to a dedicated output weight.

**Risk 4: The mask doesn't survive the int8 quantization + zlib roundtrip.**
Mitigation: The mask is int8 (0/1 values) stored as a buffer. `quantize_state_dict_int8()` at line 365-368 passes non-floating-point tensors through unchanged. The walk_mask won't be quantized — it'll be stored as-is and compress very well.

**Risk 5: The sparse structure doesn't actually help at this scale.**
Mitigation: This is a real possibility. With only 1024 tokens, the co-occurrence structure might be simple enough that the baseline model learns it easily within 10 minutes of training. The experiment plan is designed to detect this early (Experiment 1 with K=1024 is a minimal-cost test). If val_bpb doesn't improve, the idea is cleanly falsified with minimal wasted compute.

---

### Files to Create or Modify

| File | Action | Description |
|------|--------|-------------|
| `build_token_graph.py` | CREATE | Offline script to analyze bigram co-occurrence and generate walk masks |
| `train_gpt.py` | MODIFY | Add `SparseTokenFamilyHead` class, modify `GPT` class and optimizer setup |
| `records/track_*/README.md` | CREATE | Submission documentation if results beat baseline |
| `records/track_*/submission.json` | CREATE | Submission metadata |

### Order of Operations

1. Clone the repo and download data (`cached_challenge_fineweb.py --variant sp1024 --train-shards 5`)
2. Create and run `build_token_graph.py` to generate the walk mask
3. Inspect the mask: print sparsity stats, visualize the token graph, verify isolated nodes are handled
4. Embed the compressed mask into `train_gpt.py`
5. Add `SparseTokenFamilyHead` class to `train_gpt.py`
6. Modify `GPT.__init__` and `GPT.forward` to use the sparse head
7. Modify optimizer setup to handle the new parameters
8. Run Experiment 1 (K=1024) on 1×H100 for 5 minutes
9. Compare val_bpb against baseline (1.2244)
10. If improved: iterate through Experiments 2-6
11. If not improved: try the hybrid approach (Experiment 6)
12. Final submission run on 8×H100

### Success Metric

Beat the baseline val_bpb of 1.2244 by at least 0.005 (the challenge's minimum improvement threshold for new records), meaning val_bpb ≤ 1.2194, while keeping the total artifact under 16MB and training under 10 minutes on 8×H100.
