"""
Scan tokenized FineWeb shards to build a token bigram co-occurrence graph
and extract sparse connectivity masks via Node2Vec random walks.

Usage:
    python build_token_graph.py [--data-dir DIR] [--vocab-size N] [--num-shards N]
        [--walks-per-node N] [--walk-length N] [--threshold F] [--p F] [--q F]
        [--output FILE] [--target-k N]

Output: .npz file + prints base64(zlib(mask)) for embedding in train_gpt.py.
"""
from __future__ import annotations

import argparse
import base64
import random
import zlib
from pathlib import Path

import numpy as np


def load_shard(file: Path) -> np.ndarray:
    header = np.fromfile(file, dtype="<i4", count=256)
    if header.size != 256 or int(header[0]) != 20240520 or int(header[1]) != 1:
        raise ValueError(f"Bad shard header: {file}")
    num_tokens = int(header[2])
    return np.fromfile(file, dtype="<u2", count=num_tokens, offset=256 * 4)


def count_bigrams(data_dir: Path, vocab_size: int, num_shards: int) -> np.ndarray:
    counts = np.zeros((vocab_size, vocab_size), dtype=np.int64)
    shards = sorted(data_dir.glob("fineweb_train_*.bin"))[:num_shards]
    if not shards:
        raise FileNotFoundError(f"No train shards in {data_dir}")
    for i, shard in enumerate(shards):
        tokens = load_shard(shard)
        np.add.at(counts, (tokens[:-1], tokens[1:]), 1)
        print(f"  shard {i+1}/{len(shards)}: {shard.name} ({len(tokens):,} tokens)")
    return counts


def build_adjacency(counts: np.ndarray, threshold: float) -> np.ndarray:
    row_sums = counts.sum(axis=1, keepdims=True).clip(min=1)
    trans_probs = counts / row_sums
    adj = ((trans_probs > threshold) | (trans_probs.T > threshold)).astype(np.int8)
    np.fill_diagonal(adj, 0)
    return adj


def random_walk(adj: np.ndarray, node: int, walk_length: int, p: float, q: float) -> list[int]:
    neighbors_cache: dict[int, list[int]] = {}

    def get_neighbors(n: int) -> list[int]:
        if n not in neighbors_cache:
            neighbors_cache[n] = list(np.where(adj[n] != 0)[0])
        return neighbors_cache[n]

    neighs = get_neighbors(node)
    if not neighs:
        return [node]
    walk = [node]
    current = node
    for step in range(walk_length):
        neighs = get_neighbors(current)
        if not neighs:
            break
        if len(walk) < 2:
            current = random.choice(neighs)
        else:
            prev = walk[-2]
            prev_neighs = set(get_neighbors(prev))
            weights = []
            for n in neighs:
                if n == prev:
                    weights.append(1.0 / p)
                elif n in prev_neighs:
                    weights.append(1.0)
                else:
                    weights.append(1.0 / q)
            total = sum(weights)
            probs = [w / total for w in weights]
            current = neighs[np.random.choice(len(neighs), p=probs)]
        walk.append(current)
    return walk


def build_walk_mask(vocab_size: int, adj: np.ndarray, walks_per_node: int,
                    walk_length: int, p: float, q: float) -> np.ndarray:
    all_walks: list[list[int]] = []
    for node in range(vocab_size):
        for _ in range(walks_per_node):
            all_walks.append(random_walk(adj, node, walk_length, p, q))
    K = len(all_walks)
    A = np.zeros((vocab_size, K), dtype=np.uint8)
    for walk_idx, walk in enumerate(all_walks):
        for token_id in walk:
            A[token_id, walk_idx] = 1
    return A


def subsample_mask(A: np.ndarray, target_k: int) -> np.ndarray:
    """Subsample walks (columns) to reduce K, picking most diverse walks."""
    K = A.shape[1]
    if target_k >= K:
        return A
    # Greedily select walks that maximize coverage
    selected: list[int] = []
    coverage = np.zeros(A.shape[0], dtype=np.int32)
    for _ in range(target_k):
        # Score each remaining walk by how many uncovered tokens it adds
        remaining = [j for j in range(K) if j not in set(selected)]
        best_j, best_score = remaining[0], -1
        for j in remaining:
            score = np.sum((A[:, j] == 1) & (coverage == 0))
            if score > best_score:
                best_score = score
                best_j = j
        selected.append(best_j)
        coverage += A[:, best_j]
    return A[:, selected]


def compress_mask(A: np.ndarray) -> str:
    raw = A.tobytes()
    compressed = zlib.compress(raw, 9)
    return base64.b64encode(compressed).decode("ascii")


def print_diagnostics(adj: np.ndarray, A: np.ndarray, blob: str, vocab_size: int) -> None:
    edges = np.sum(adj) // 2
    isolated = np.sum(adj.sum(axis=1) == 0)
    avg_degree = adj.sum(axis=1).mean()
    K = A.shape[1]
    nnz = np.sum(A)
    sparsity = 1.0 - nnz / A.size
    family_sizes = A.sum(axis=0)
    token_memberships = A.sum(axis=1)
    uncovered = np.sum(token_memberships == 0)
    blob_bytes = len(blob)

    print(f"\n=== Graph Stats ===")
    print(f"  Vocab size: {vocab_size}")
    print(f"  Edges: {edges:,}")
    print(f"  Isolated nodes: {isolated}")
    print(f"  Avg degree: {avg_degree:.1f}")
    print(f"\n=== Walk Mask (shape {A.shape}) ===")
    print(f"  Families (K): {K}")
    print(f"  Nonzeros: {nnz:,} / {A.size:,}")
    print(f"  Sparsity: {sparsity:.4%}")
    print(f"  Family size — min: {family_sizes.min()}, mean: {family_sizes.mean():.1f}, max: {family_sizes.max()}")
    print(f"  Token memberships — min: {token_memberships.min()}, mean: {token_memberships.mean():.1f}, max: {token_memberships.max()}")
    print(f"  Uncovered tokens: {uncovered}")
    print(f"\n=== Compressed Mask ===")
    print(f"  Base64 length: {blob_bytes} chars ({blob_bytes} bytes in code)")
    print(f"  Raw mask bytes: {A.nbytes:,}")
    print(f"  Zlib compressed: {len(zlib.compress(A.tobytes(), 9)):,} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build token co-occurrence graph and walk masks")
    parser.add_argument("--data-dir", type=str, default="./data/datasets/fineweb10B_sp1024")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--num-shards", type=int, default=5)
    parser.add_argument("--walks-per-node", type=int, default=3)
    parser.add_argument("--walk-length", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--q", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="token_families.npz")
    parser.add_argument("--target-k", type=int, nargs="+", default=[64, 128, 256],
                        help="Target K values to produce subsampled masks for")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    data_dir = Path(args.data_dir)

    print(f"=== Counting bigrams from {args.num_shards} shards ===")
    counts = count_bigrams(data_dir, args.vocab_size, args.num_shards)
    total_bigrams = counts.sum()
    print(f"Total bigrams: {total_bigrams:,}")

    print(f"\n=== Building adjacency (threshold={args.threshold}) ===")
    adj = build_adjacency(counts, args.threshold)

    print(f"\n=== Running Node2Vec walks (walks/node={args.walks_per_node}, length={args.walk_length}, p={args.p}, q={args.q}) ===")
    full_mask = build_walk_mask(args.vocab_size, adj, args.walks_per_node, args.walk_length, args.p, args.q)

    # Save full mask and produce subsampled versions
    save_data: dict = {
        "adjacency": adj,
        "full_walk_mask": full_mask,
        "vocab_size": args.vocab_size,
        "walks_per_node": args.walks_per_node,
        "walk_length": args.walk_length,
        "threshold": args.threshold,
        "p": args.p,
        "q": args.q,
        "seed": args.seed,
    }

    print(f"\nFull mask (K={full_mask.shape[1]}):")
    full_blob = compress_mask(full_mask)
    print_diagnostics(adj, full_mask, full_blob, args.vocab_size)

    for target_k in sorted(args.target_k):
        if target_k >= full_mask.shape[1]:
            continue
        sub = subsample_mask(full_mask, target_k)
        blob = compress_mask(sub)
        save_data[f"walk_mask_k{target_k}"] = sub
        print(f"\n{'='*60}")
        print(f"Subsampled mask (K={target_k}):")
        print_diagnostics(adj, sub, blob, args.vocab_size)
        print(f"\n--- Base64 blob for train_gpt.py (K={target_k}) ---")
        print(f'_WALK_MASK_B64 = "{blob}"')
        print(f'_WALK_MASK_SHAPE = ({args.vocab_size}, {target_k})')

    np.savez_compressed(args.output, **save_data)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
