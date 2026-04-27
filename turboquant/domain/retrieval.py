from __future__ import annotations

# Standard library imports
import math
from typing import Tuple

# Third-party imports
import torch
from tqdm.auto import tqdm

# Local application imports
from .quantization import from_blocks, rotate_hadamard, to_blocks


def synthetic_embeddings(
    n_db: int,
    n_q: int,
    d: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Description:
    ---------------
        Create clustered synthetic embeddings for ANN experiments.

    Args:
    ---------------
        n_db: Number of database embeddings
        n_q: Number of query embeddings
        d: Embedding dimension
        seed: Random seed
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    clusters = max(8, min(64, n_db // 16))
    centers = torch.randn((clusters, d), generator=generator)
    centers = torch.nn.functional.normalize(centers, dim=-1)
    labels = torch.randint(0, clusters, (n_db,), generator=generator)
    db = centers[labels] + 0.10 * torch.randn((n_db, d), generator=generator)
    db = torch.nn.functional.normalize(db, dim=-1)
    q_labels = torch.randint(0, clusters, (n_q,), generator=generator)
    queries = centers[q_labels] + 0.10 * torch.randn(
        (n_q, d),
        generator=generator,
    )
    queries = torch.nn.functional.normalize(queries, dim=-1)
    return db, queries


def random_project(x: torch.Tensor, out_dim: int, seed: int) -> torch.Tensor:
    """
    Description:
    ---------------
        Project embeddings into a lower-dimensional normalized space.

    Args:
    ---------------
        x: Input embedding matrix
        out_dim: Output dimension
        seed: Random seed for the projection matrix
    """
    if out_dim <= 0 or out_dim >= x.shape[-1]:
        return x
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    projection = torch.randn(
        (x.shape[-1], out_dim),
        generator=generator,
        dtype=torch.float32,
    ) / math.sqrt(out_dim)
    projected = x.float() @ projection
    return torch.nn.functional.normalize(projected, dim=-1)


def topk_indices(sim: torch.Tensor, k: int) -> torch.Tensor:
    """
    Description:
    ---------------
        Return the top-k indices for each similarity row.

    Args:
    ---------------
        sim: Similarity matrix
        k: Number of indices to return
    """
    return torch.topk(sim, k=k, dim=-1).indices


def recall_at_k(pred: torch.Tensor, truth: torch.Tensor) -> float:
    """
    Description:
    ---------------
        Compute recall@k from predicted and reference neighbor indices.

    Args:
    ---------------
        pred: Predicted top-k indices
        truth: Reference top-k indices
    """
    k = truth.shape[-1]
    hits = 0.0
    for row_index in range(truth.shape[0]):
        pred_set = set(pred[row_index].tolist())
        truth_set = set(truth[row_index].tolist())
        hits += len(pred_set.intersection(truth_set)) / k
    return float(hits / truth.shape[0])


def scalar_no_rotation_quantize(x: torch.Tensor, bits: int) -> torch.Tensor:
    """
    Description:
    ---------------
        Apply a simple per-vector uniform quantizer without rotation.

    Args:
    ---------------
        x: Input tensor
        bits: Number of quantization bits
    """
    levels = 2**bits
    max_abs = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    step = 2 * max_abs / (levels - 1)
    q = torch.round((x + max_abs) / step).clamp(0, levels - 1)
    xq = q * step - max_abs
    return xq


def rabitq_like_sign_rotation(
    x: torch.Tensor,
    block_size: int,
    seed: int,
) -> torch.Tensor:
    """
    Description:
    ---------------
        Approximate the RabitQ sign-rotation baseline used in the ANN study.

    Args:
    ---------------
        x: Input tensor
        block_size: Hadamard block size
        seed: Seed for the signed rotation
    """
    blocks, orig_d, _padding = to_blocks(x.float(), block_size)
    norms = blocks.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    unit = blocks / norms
    rotated = rotate_hadamard(unit, seed=seed, inverse=False)
    signs = torch.sign(rotated)
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)

    # This keeps only sign information and restores average coordinate scale.
    rotated_q = signs / math.sqrt(block_size)
    unit_q = rotate_hadamard(rotated_q, seed=seed, inverse=True)
    xq = from_blocks(unit_q * norms, orig_d)
    return xq.to(dtype=x.dtype)


def kmeans_torch(
    x: torch.Tensor,
    k: int,
    iters: int,
    seed: int,
) -> torch.Tensor:
    """
    Description:
    ---------------
        Train a small k-means codebook with pure PyTorch operations.

    Args:
    ---------------
        x: Input tensor
        k: Number of clusters
        iters: Number of training iterations
        seed: Random seed for centroid initialization
    """
    n, _d = x.shape
    k = min(k, n)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    indices = torch.randperm(n, generator=generator)[:k].to(x.device)
    centroids = x.index_select(0, indices).contiguous()
    for _ in range(iters):
        distances = torch.cdist(x, centroids, p=2)
        labels = distances.argmin(dim=1)
        new_centroids = torch.zeros_like(centroids)
        counts = (
            torch.bincount(labels, minlength=k)
            .float()
            .to(x.device)
            .clamp_min(1.0)
        )
        new_centroids.index_add_(0, labels, x)
        new_centroids = new_centroids / counts.unsqueeze(-1)
        empty = counts <= 1.0
        if empty.any():
            reindex = torch.randperm(
                n,
                generator=generator,
            )[: int(empty.sum())].to(x.device)
            new_centroids[empty] = x.index_select(0, reindex)
        centroids = new_centroids
    return centroids


def pq_train_decode(
    db: torch.Tensor,
    bits_per_coord: int,
    max_clusters: int,
    iters: int,
    seed: int,
) -> torch.Tensor:
    """
    Description:
    ---------------
        Train a small product-quantization baseline and decode the database.

    Args:
    ---------------
        db: Database embeddings
        bits_per_coord: Effective bit budget per coordinate
        max_clusters: Upper bound on k-means cluster count
        iters: Number of k-means iterations
        seed: Random seed
    """
    max_subdim = max(
        1,
        int(math.floor(math.log2(max_clusters) / max(bits_per_coord, 1))),
    )
    subdim = max(1, min(4, max_subdim))
    dimension = db.shape[-1]
    padding = (subdim - (dimension % subdim)) % subdim
    x = (
        torch.nn.functional.pad(db.float(), (0, padding))
        if padding
        else db.float()
    )
    num_subquantizers = x.shape[-1] // subdim
    clusters = min(
        max_clusters,
        2 ** max(1, bits_per_coord * subdim),
        db.shape[0],
    )
    decoded_parts = []
    for index in tqdm(
        range(num_subquantizers),
        desc="PQ subquantizers",
        leave=False,
    ):
        sub = x[:, index * subdim : (index + 1) * subdim]
        centroids = kmeans_torch(
            sub,
            k=clusters,
            iters=iters,
            seed=seed + index,
        )
        labels = torch.cdist(sub, centroids, p=2).argmin(dim=1)
        decoded_parts.append(centroids.index_select(0, labels))
    xq = torch.cat(decoded_parts, dim=-1)[..., :dimension]
    return xq.to(dtype=db.dtype)
