from __future__ import annotations

# Standard library imports
import math
from typing import Dict, Optional, Tuple

# Third-party imports
import torch

_CODEBOOK_CACHE: Dict[
    Tuple[int, str, str],
    Tuple[torch.Tensor, torch.Tensor],
] = {}
_SIGN_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}
_QJL_CACHE: Dict[Tuple[int, int, int, str], torch.Tensor] = {}


def is_power_of_two(n: int) -> bool:
    """
    Description:
    ---------------
        Check whether an integer is a positive power of two.

    Args:
    ---------------
        n: Integer value to validate
    """
    return n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    """
    Description:
    ---------------
        Return the smallest power of two that is greater than or equal to n.

    Args:
    ---------------
        n: Input integer
    """
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def normal_lloyd_max_codebook(
    bits: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    iterations: int = 80,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Description:
    ---------------
        Build a Lloyd-Max scalar codebook for a standard normal source.

    Args:
    ---------------
        bits: Number of quantization bits
        device: Target device for the codebook tensors
        dtype: Output tensor dtype
        iterations: Number of Lloyd-Max refinement iterations
    """
    bits = int(bits)
    cache_key = (bits, str(device), str(dtype))
    if cache_key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[cache_key]

    if bits < 0:
        raise ValueError("bits must be non-negative")
    if bits == 0:
        levels = torch.zeros(1, device=device, dtype=dtype)
        boundaries = torch.empty(0, device=device, dtype=dtype)
        _CODEBOOK_CACHE[cache_key] = (levels, boundaries)
        return levels, boundaries

    codebook_size = 2**bits
    work_dtype = torch.float64
    normal = torch.distributions.Normal(
        torch.tensor(0.0, dtype=work_dtype),
        torch.tensor(1.0, dtype=work_dtype),
    )
    probabilities = (
        torch.arange(codebook_size, dtype=work_dtype) + 0.5
    ) / codebook_size
    levels = normal.icdf(probabilities)
    sqrt_two = math.sqrt(2.0)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def phi(tensor: torch.Tensor) -> torch.Tensor:
        """
        Description:
        ---------------
            Evaluate the standard normal probability density function.

        Args:
        ---------------
            tensor: Input tensor
        """
        return torch.exp(-0.5 * tensor * tensor) * inv_sqrt_2pi

    def Phi(tensor: torch.Tensor) -> torch.Tensor:
        """
        Description:
        ---------------
            Evaluate the standard normal cumulative distribution function.

        Args:
        ---------------
            tensor: Input tensor
        """
        return 0.5 * (1.0 + torch.erf(tensor / sqrt_two))

    for _ in range(iterations):
        # The midpoint boundaries define the Voronoi cells for Lloyd-Max.
        boundaries = 0.5 * (levels[:-1] + levels[1:])
        lower = torch.cat(
            [torch.tensor([-float("inf")], dtype=work_dtype), boundaries]
        )
        upper = torch.cat(
            [boundaries, torch.tensor([float("inf")], dtype=work_dtype)]
        )
        probabilities_bin = (Phi(upper) - Phi(lower)).clamp_min(1e-300)
        phi_lower = phi(lower)
        phi_upper = phi(upper)

        # Infinite boundaries must contribute exactly zero density mass.
        phi_lower = torch.where(
            torch.isfinite(lower),
            phi_lower,
            torch.zeros_like(phi_lower),
        )
        phi_upper = torch.where(
            torch.isfinite(upper),
            phi_upper,
            torch.zeros_like(phi_upper),
        )
        new_levels = (phi_lower - phi_upper) / probabilities_bin

        # Enforcing symmetry prevents slow numerical drift across iterations.
        levels = 0.5 * (new_levels - torch.flip(new_levels, dims=[0]))

    boundaries = 0.5 * (levels[:-1] + levels[1:])
    levels = levels.to(device=device, dtype=dtype)
    boundaries = boundaries.to(device=device, dtype=dtype)
    _CODEBOOK_CACHE[cache_key] = (levels, boundaries)
    return levels, boundaries


def quantize_standard_normal(z: torch.Tensor, bits: int) -> torch.Tensor:
    """
    Description:
    ---------------
        Quantize values that follow a standard normal coordinate model.

    Args:
    ---------------
        z: Tensor to quantize
        bits: Number of quantization bits
    """
    if bits <= 0:
        return torch.zeros_like(z)
    levels, boundaries = normal_lloyd_max_codebook(
        bits,
        z.device,
        torch.float32,
    )
    flat = z.float().reshape(-1)
    codes = torch.bucketize(flat, boundaries)
    out = levels[codes].reshape_as(z.float())
    return out.to(dtype=z.dtype)


def mixed_bit_mask_from_data(
    z: torch.Tensor,
    avg_bits: float,
    policy: str = "channel_magnitude",
) -> Optional[torch.Tensor]:
    """
    Description:
    ---------------
        Select the channels that receive the higher bit-width for fractional
        effective quantization rates.

    Args:
    ---------------
        z: Rotated tensor used for calibration
        avg_bits: Effective average bit-width
        policy: Channel-selection policy
    """
    low_bits = math.floor(avg_bits)
    high_bits = math.ceil(avg_bits)
    if abs(avg_bits - round(avg_bits)) < 1e-9 or low_bits == high_bits:
        return None

    dimension = z.shape[-1]
    num_high = int(round((avg_bits - low_bits) * dimension))
    num_high = max(0, min(dimension, num_high))
    mask = torch.zeros(dimension, dtype=torch.bool, device=z.device)
    if num_high == 0:
        return mask

    if policy == "first":
        mask[:num_high] = True
    elif policy == "channel_magnitude":
        statistic = z.float().abs().reshape(-1, dimension).mean(dim=0)
        indices = torch.topk(statistic, k=num_high, largest=True).indices
        mask[indices] = True
    else:
        raise ValueError(f"Unknown fractional policy: {policy}")
    return mask


def quantize_mixed_bits(
    z: torch.Tensor,
    avg_bits: float,
    high_bit_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Description:
    ---------------
        Quantize a tensor using an integer or fractional effective bit-width.

    Args:
    ---------------
        z: Tensor to quantize
        avg_bits: Effective average bit-width
        high_bit_mask: Optional fixed mask for higher-bit channels
    """
    if abs(avg_bits - round(avg_bits)) < 1e-9:
        return quantize_standard_normal(z, int(round(avg_bits)))

    low_bits = int(math.floor(avg_bits))
    high_bits = int(math.ceil(avg_bits))
    if high_bit_mask is None:
        high_bit_mask = mixed_bit_mask_from_data(
            z,
            avg_bits,
            policy="channel_magnitude",
        )

    z_low = quantize_standard_normal(z, low_bits)
    z_high = quantize_standard_normal(z, high_bits)
    view_shape = [1] * (z.ndim - 1) + [z.shape[-1]]
    mask = high_bit_mask.view(*view_shape)
    return torch.where(mask, z_high, z_low)


def random_signs(
    n: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Description:
    ---------------
        Generate a cached vector of random Rademacher signs.

    Args:
    ---------------
        n: Number of signs
        seed: Random seed
        device: Target device
        dtype: Output dtype
    """
    cache_key = (n, seed, str(device))
    if cache_key in _SIGN_CACHE:
        return _SIGN_CACHE[cache_key].to(dtype=dtype)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    signs = torch.randint(0, 2, (n,), generator=generator, dtype=torch.int8)
    signs = signs.to(torch.float32).mul_(2).sub_(1).to(device)
    _SIGN_CACHE[cache_key] = signs
    return signs.to(dtype=dtype)


def fwht_normalized(x: torch.Tensor) -> torch.Tensor:
    """
    Description:
    ---------------
        Apply a normalized Fast Walsh-Hadamard transform along the last axis.

    Args:
    ---------------
        x: Input tensor with a power-of-two last dimension
    """
    width = x.shape[-1]
    if not is_power_of_two(width):
        raise ValueError(
            f"FWHT requires power-of-two last dimension, got {width}"
        )

    transformed = x.contiguous().clone()
    original_shape = transformed.shape
    transformed = transformed.reshape(-1, width)
    stride = 1
    while stride < width:
        view = transformed.view(-1, width // (2 * stride), 2, stride)
        left = view[:, :, 0, :].clone()
        right = view[:, :, 1, :].clone()
        view[:, :, 0, :] = left + right
        view[:, :, 1, :] = left - right
        stride *= 2
    transformed = transformed.reshape(original_shape)
    return transformed / math.sqrt(width)


def rotate_hadamard(
    blocks: torch.Tensor,
    seed: int,
    inverse: bool = False,
) -> torch.Tensor:
    """
    Description:
    ---------------
        Apply the signed Hadamard rotation used by TurboQuant.

    Args:
    ---------------
        blocks: Tensor of vector blocks
        seed: Seed used for the sign pattern
        inverse: Whether to apply the inverse transform
    """
    signs = random_signs(
        blocks.shape[-1],
        seed,
        blocks.device,
        blocks.dtype,
    )
    if inverse:
        return fwht_normalized(blocks) * signs
    return fwht_normalized(blocks * signs)


def to_blocks(
    x: torch.Tensor,
    block_size: int,
) -> Tuple[torch.Tensor, int, int]:
    """
    Description:
    ---------------
        Pad and reshape vectors into fixed-size Hadamard blocks.

    Args:
    ---------------
        x: Input tensor
        block_size: Desired block size
    """
    original_dimension = x.shape[-1]
    if block_size <= 0:
        block_size = next_power_of_two(original_dimension)
    if not is_power_of_two(block_size):
        raise ValueError(
            "block_size must be a power of two for the Hadamard rotation"
        )

    padding = (block_size - (original_dimension % block_size)) % block_size
    if padding:
        x = torch.nn.functional.pad(x, (0, padding))
    num_blocks = x.shape[-1] // block_size
    blocks = x.reshape(*x.shape[:-1], num_blocks, block_size)
    return blocks, original_dimension, padding


def from_blocks(blocks: torch.Tensor, orig_d: int) -> torch.Tensor:
    """
    Description:
    ---------------
        Merge block tensors back into the original vector shape.

    Args:
    ---------------
        blocks: Block representation
        orig_d: Original vector dimension
    """
    merged = blocks.reshape(
        *blocks.shape[:-2],
        blocks.shape[-2] * blocks.shape[-1],
    )
    return merged[..., :orig_d]


@torch.no_grad()
def turboquant_mse_reconstruct(
    x: torch.Tensor,
    bits: float,
    block_size: int = 256,
    seed: int = 0,
    high_bit_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Description:
    ---------------
        Reconstruct vectors using the TurboQuant MSE-oriented pipeline.

    Args:
    ---------------
        x: Input tensor
        bits: Effective average bit-width
        block_size: Hadamard block size
        seed: Seed for the random rotation
        high_bit_mask: Optional mask for fractional bit allocation
    """
    input_dtype = x.dtype
    x_work = x.float()
    blocks, original_dimension, _padding = to_blocks(x_work, block_size)
    norms = blocks.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    unit = blocks / norms
    rotated = rotate_hadamard(unit, seed=seed, inverse=False)
    z = rotated * math.sqrt(block_size)
    zq = quantize_mixed_bits(z, bits, high_bit_mask=high_bit_mask)
    rotated_q = zq / math.sqrt(block_size)
    unit_q = rotate_hadamard(rotated_q, seed=seed, inverse=True)
    xq_blocks = unit_q * norms
    xq = from_blocks(xq_blocks, original_dimension)
    return xq.to(dtype=input_dtype)


@torch.no_grad()
def qjl_residual_reconstruct(
    r: torch.Tensor,
    block_size: int = 256,
    seed: int = 10_000,
    projection_dim: Optional[int] = None,
    chunk_vectors: int = 32768,
) -> torch.Tensor:
    """
    Description:
    ---------------
        Reconstruct a residual using the Gaussian QJL sign sketch.

    Args:
    ---------------
        r: Residual tensor
        block_size: Hadamard block size
        seed: Random seed for the Gaussian sketch
        projection_dim: Optional projection dimension
        chunk_vectors: Chunk size for bounded memory reconstruction
    """
    input_dtype = r.dtype
    r_work = r.float()
    blocks, original_dimension, _padding = to_blocks(r_work, block_size)
    flat = blocks.reshape(-1, block_size)
    projection_count = projection_dim or block_size
    cache_key = (block_size, projection_count, seed, str(r.device))

    if cache_key in _QJL_CACHE:
        sketch_matrix = _QJL_CACHE[cache_key]
    else:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        sketch_matrix = torch.randn(
            (projection_count, block_size),
            generator=generator,
            dtype=torch.float32,
        ).to(r.device)
        _QJL_CACHE[cache_key] = sketch_matrix

    reconstructed = torch.empty_like(flat)
    scale_const = math.sqrt(math.pi / 2.0)
    for start in range(0, flat.shape[0], chunk_vectors):
        end = min(flat.shape[0], start + chunk_vectors)
        chunk = flat[start:end]
        norms = chunk.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        unit = chunk / norms
        projections = unit @ sketch_matrix.t()
        signs = torch.sign(projections)
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)

        # The scale restores the unbiased QJL reconstruction in expectation.
        rec = (signs @ sketch_matrix) * (
            scale_const / float(projection_count)
        ) * norms
        reconstructed[start:end] = rec

    out_blocks = reconstructed.reshape_as(blocks)
    out = from_blocks(out_blocks, original_dimension)
    return out.to(dtype=input_dtype)


@torch.no_grad()
def turboquant_prod_reconstruct(
    x: torch.Tensor,
    bits: int,
    block_size: int = 256,
    seed: int = 0,
    qjl_projection_dim: Optional[int] = None,
) -> torch.Tensor:
    """
    Description:
    ---------------
        Reconstruct vectors using the TurboQuant product-preserving pipeline.

    Args:
    ---------------
        x: Input tensor
        bits: Total effective bit-width
        block_size: Hadamard block size
        seed: Seed for the random rotation
        qjl_projection_dim: Optional QJL projection dimension
    """
    bits = int(bits)
    if bits <= 1:
        x_mse = torch.zeros_like(x)
    else:
        x_mse = turboquant_mse_reconstruct(
            x,
            bits=bits - 1,
            block_size=block_size,
            seed=seed,
        )
    residual = x - x_mse
    residual_q = qjl_residual_reconstruct(
        residual,
        block_size=block_size,
        seed=seed + 100_000,
        projection_dim=qjl_projection_dim,
    )
    return x_mse + residual_q


def normalized_random_vectors(
    n: int,
    d: int,
    device: torch.device,
    seed: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Description:
    ---------------
        Sample random unit vectors for synthetic validation experiments.

    Args:
    ---------------
        n: Number of vectors
        d: Vector dimension
        device: Target device
        seed: Random seed
        dtype: Output dtype
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x = torch.randn(
        (n, d),
        generator=generator,
        dtype=torch.float32,
    ).to(device)
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return x.to(dtype=dtype)
