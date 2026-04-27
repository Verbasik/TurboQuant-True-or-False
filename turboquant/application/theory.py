from __future__ import annotations

# Standard library imports
import argparse
import math

# Third-party imports
import numpy as np
import torch
from tqdm.auto import tqdm

# Local application imports
from turboquant.domain.models import ExperimentResult
from turboquant.domain.quantization import (
    next_power_of_two,
    normalized_random_vectors,
    rotate_hadamard,
    to_blocks,
    turboquant_mse_reconstruct,
    turboquant_prod_reconstruct,
)
from turboquant.infrastructure.reporting import Reporter
from turboquant.infrastructure.runtime import cleanup_cuda, get_device, timed


def run_toy_examples(args: argparse.Namespace, reporter: Reporter) -> None:
    """
    Description:
    ---------------
        Validate the small arithmetic and QJL examples described in the
        TurboQuant overview.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
    """
    with timed() as elapsed:
        dimension = 1536
        bits = 4
        float_bits = 32 * dimension
        quant_bits = bits * dimension
        float_bytes = float_bits // 8
        quant_bytes = quant_bits // 8
        compression = float_bits / quant_bits

        x = np.array([0.72, -1.31], dtype=np.float64)
        xq = np.array([0.5, -1.5], dtype=np.float64)
        mse = float(np.sum((x - xq) ** 2))
        y = np.array([1.0, 2.0], dtype=np.float64)
        true_ip = float(np.dot(y, x))
        approx_ip = float(np.dot(y, xq))
        ip_sqerr = float((true_ip - approx_ip) ** 2)

        matrix = np.array(
            [
                [1.2, -0.8, 0.5, 1.0],
                [-0.4, 1.5, -0.6, 0.3],
                [0.8, 0.2, 1.1, -0.7],
                [-1.3, 0.6, -0.4, 0.9],
            ],
            dtype=np.float64,
        )
        qjl_x = np.array([0.70, 0.50, -0.30, -0.40], dtype=np.float64)
        qjl_y = np.array([0.6, -0.4, 0.5, 0.5], dtype=np.float64)
        qjl_signs = np.sign(matrix @ qjl_x)
        qjl_signs[qjl_signs == 0] = 1
        reconstruction = (
            math.sqrt(math.pi / 2.0) * (matrix.T @ qjl_signs) / 4.0
        )
        qjl_true_ip = float(np.dot(qjl_y, qjl_x))
        qjl_est_ip = float(np.dot(qjl_y, reconstruction))

        metrics = {
            "float32_bits": float_bits,
            "float32_bytes": float_bytes,
            "quant_bits": quant_bits,
            "quant_bytes": quant_bytes,
            "compression_32_to_4bit": compression,
            "toy_mse": mse,
            "toy_inner_product_true": true_ip,
            "toy_inner_product_approx": approx_ip,
            "toy_inner_product_sqerr": ip_sqerr,
            "qjl_signs": qjl_signs.astype(int).tolist(),
            "qjl_reconstruction": [
                round(float(value), 6)
                for value in reconstruction.tolist()
            ],
            "qjl_true_ip": qjl_true_ip,
            "qjl_one_shot_est_ip": qjl_est_ip,
        }
        ok = (
            abs(compression - 8.0) < 1e-12
            and abs(mse - 0.0845) < 1e-12
            and abs(ip_sqerr - 0.36) < 1e-12
        )
        reporter.add(
            ExperimentResult(
                name="toy_arithmetic_and_qjl_example",
                hypothesis=(
                    "The arithmetic examples in the overview are internally "
                    "consistent."
                ),
                status="PASS" if ok else "FAIL",
                metrics=metrics,
                notes=(
                    "The QJL one-shot estimate is intentionally noisy at d=4; "
                    "unbiasedness is tested separately."
                ),
                seconds=elapsed(),
            )
        )


def run_rotation_validation(
    args: argparse.Namespace,
    reporter: Reporter,
) -> None:
    """
    Description:
    ---------------
        Validate that the signed Hadamard rotation spreads energy and produces
        approximately homogeneous coordinates.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
    """
    device = get_device(not args.cpu)
    with timed() as elapsed:
        dimension = args.synthetic_dim
        num_vectors = args.synthetic_n
        block = (
            next_power_of_two(dimension)
            if dimension <= args.block_size
            else args.block_size
        )
        if dimension % block != 0 and dimension > block:
            dimension = (dimension // block) * block

        sparse = torch.zeros((num_vectors, dimension), device=device)
        sparse[:, 0] = 1.0
        random_vectors = normalized_random_vectors(
            num_vectors,
            dimension,
            device,
            seed=args.seed + 101,
        )

        sparse_blocks, _, _padding = to_blocks(sparse.float(), block)
        sparse_rot = rotate_hadamard(
            sparse_blocks
            / sparse_blocks.norm(dim=-1, keepdim=True).clamp_min(1e-12),
            seed=args.seed,
        )
        before = sparse_blocks.reshape(-1, block)
        after = sparse_rot.reshape(-1, block)
        before_energy = before.pow(2).mean(dim=0)
        after_energy = after.pow(2).mean(dim=0)
        before_cv = float(
            before_energy.std() / before_energy.mean().clamp_min(1e-12)
        )
        after_cv = float(
            after_energy.std() / after_energy.mean().clamp_min(1e-12)
        )
        max_abs_before = float(before.abs().amax(dim=-1).mean())
        max_abs_after = float(after.abs().amax(dim=-1).mean())

        rand_blocks, _, _padding = to_blocks(random_vectors.float(), block)
        rand_rot = rotate_hadamard(
            rand_blocks
            / rand_blocks.norm(dim=-1, keepdim=True).clamp_min(1e-12),
            seed=args.seed + 1,
        )
        var_after = float(rand_rot.var(unbiased=False))
        expected_var = 1.0 / block

        # Scaling by sqrt(d) makes the coordinate distribution easier to
        # compare against the standard normal reference.
        z = rand_rot.reshape(-1) * math.sqrt(block)
        z_mean = float(z.mean())
        z_var = float(z.var(unbiased=False))
        z_kurt = float(
            ((z - z.mean()) ** 4).mean()
            / (z.var(unbiased=False).clamp_min(1e-12) ** 2)
        )
        metrics = {
            "dimension": dimension,
            "block_size": block,
            "energy_cv_before": before_cv,
            "energy_cv_after": after_cv,
            "mean_max_abs_before": max_abs_before,
            "mean_max_abs_after": max_abs_after,
            "coordinate_var_after": var_after,
            "expected_var": expected_var,
            "sqrt_d_scaled_mean": z_mean,
            "sqrt_d_scaled_var": z_var,
            "sqrt_d_scaled_kurtosis": z_kurt,
        }
        ok = (
            after_cv < before_cv * 0.25
            and max_abs_after < max_abs_before * 0.35
            and abs(z_var - 1.0) < 0.10
        )
        reporter.add(
            ExperimentResult(
                name="random_rotation_energy_spreading",
                hypothesis=(
                    "Random orthogonal rotation spreads vector energy and "
                    "makes coordinates approximately homogeneous."
                ),
                status="PASS" if ok else "WARN",
                metrics=metrics,
                notes=(
                    "Uses signed-Hadamard rotation; the sphere-coordinate "
                    "density is approximated by sqrt(d)-scaled normal "
                    "statistics."
                ),
                seconds=elapsed(),
            )
        )
        cleanup_cuda()


def run_mse_rate(args: argparse.Namespace, reporter: Reporter) -> None:
    """
    Description:
    ---------------
        Measure how TurboQuant MSE distortion decays with increasing bit-width.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
    """
    device = get_device(not args.cpu)
    with timed() as elapsed:
        dimension = args.synthetic_dim
        num_vectors = args.synthetic_n
        x = normalized_random_vectors(
            num_vectors,
            dimension,
            device,
            seed=args.seed + 202,
        )
        rows = []
        for bits in [int(value) for value in args.bits]:
            xq = turboquant_mse_reconstruct(
                x,
                bits=bits,
                block_size=args.block_size,
                seed=args.seed + bits,
            )
            distortion = float(((x - xq).pow(2).sum(dim=-1)).mean())
            lower_bound = 4.0 ** (-bits)
            rows.append(
                {
                    "bits": bits,
                    "distortion": distortion,
                    "shannon_lower_4^-b": lower_bound,
                    "constant_factor": distortion / lower_bound,
                }
            )
        bit_arr = np.array([row["bits"] for row in rows], dtype=np.float64)
        log2_arr = np.log2(
            np.array([row["distortion"] for row in rows], dtype=np.float64)
            + 1e-300
        )
        slope = (
            float(np.polyfit(bit_arr, log2_arr, deg=1)[0])
            if len(rows) >= 2
            else float("nan")
        )
        metrics = {
            "dimension": dimension,
            "n_vectors": num_vectors,
            "rows": rows,
            "log2_distortion_slope_per_bit": slope,
            "target_slope": -2.0,
        }
        ok = slope < -1.55 and all(
            np.isfinite([row["constant_factor"] for row in rows])
        )
        reporter.add(
            ExperimentResult(
                name="turboquant_mse_4_power_minus_b",
                hypothesis=(
                    "TurboQuant-mse distortion decays exponentially with "
                    "bit-width, approximately as 4^-b."
                ),
                status="PASS" if ok else "WARN",
                metrics=metrics,
                notes=(
                    "Constant factors depend on the pure-PyTorch normal "
                    "Lloyd-Max implementation and block size."
                ),
                seconds=elapsed(),
            )
        )
        cleanup_cuda()


def run_inner_product_bias(
    args: argparse.Namespace,
    reporter: Reporter,
) -> None:
    """
    Description:
    ---------------
        Compare inner-product bias for MSE-only and product-preserving
        TurboQuant reconstructions.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
    """
    device = get_device(not args.cpu)
    with timed() as elapsed:
        dimension = args.synthetic_dim
        num_vectors = max(128, min(args.synthetic_n, 2048))
        x = normalized_random_vectors(
            num_vectors,
            dimension,
            device,
            seed=args.seed + 303,
        )

        # Using y=x makes norm shrinkage bias especially easy to detect.
        y = x.clone()
        true_ip = (x * y).sum(dim=-1)
        bits = max(2, min(4, int(args.bits[-1])))
        mse_estimates = []
        prod_estimates = []
        seeds = [args.seed + 10_000 + i for i in range(args.bias_trials)]
        for seed in tqdm(seeds, desc="bias trials", leave=False):
            x_mse = turboquant_mse_reconstruct(
                x,
                bits=bits,
                block_size=args.block_size,
                seed=seed,
            )
            x_prod = turboquant_prod_reconstruct(
                x,
                bits=bits,
                block_size=args.block_size,
                seed=seed,
            )
            mse_estimates.append(
                (x_mse * y).sum(dim=-1).detach().float().cpu()
            )
            prod_estimates.append(
                (x_prod * y).sum(dim=-1).detach().float().cpu()
            )
        true_cpu = true_ip.detach().float().cpu()
        mse_stack = torch.stack(mse_estimates, dim=0)
        prod_stack = torch.stack(prod_estimates, dim=0)
        mse_mean = mse_stack.mean(dim=0)
        prod_mean = prod_stack.mean(dim=0)
        mse_bias = mse_mean - true_cpu
        prod_bias = prod_mean - true_cpu
        mse_abs_bias = float(mse_bias.abs().mean())
        prod_abs_bias = float(prod_bias.abs().mean())
        mse_signed_bias = float(mse_bias.mean())
        prod_signed_bias = float(prod_bias.mean())
        mse_ip_mse = float(((mse_stack[0] - true_cpu) ** 2).mean())
        prod_ip_mse = float(((prod_stack[0] - true_cpu) ** 2).mean())
        metrics = {
            "dimension": dimension,
            "n_vectors": num_vectors,
            "bits_total_prod": bits,
            "trials_over_quantizer_randomness": len(seeds),
            "mse_only_mean_abs_bias": mse_abs_bias,
            "prod_qjl_mean_abs_bias": prod_abs_bias,
            "mse_only_signed_bias": mse_signed_bias,
            "prod_qjl_signed_bias": prod_signed_bias,
            "mse_only_one_shot_ip_mse": mse_ip_mse,
            "prod_qjl_one_shot_ip_mse": prod_ip_mse,
            "bias_reduction_factor": mse_abs_bias / max(prod_abs_bias, 1e-12),
        }
        ok = (
            abs(prod_signed_bias) < abs(mse_signed_bias) * 0.5
            and prod_abs_bias < mse_abs_bias * 0.95
        )
        reporter.add(
            ExperimentResult(
                name="inner_product_bias_mse_vs_prod",
                hypothesis=(
                    "MSE-optimal quantization is biased for inner products; "
                    "adding QJL residual correction reduces bias."
                ),
                status="PASS" if ok else "WARN",
                metrics=metrics,
                notes=(
                    "Product one-shot variance can be higher; unbiasedness is "
                    "assessed by averaging over random quantizer draws."
                ),
                seconds=elapsed(),
            )
        )
        cleanup_cuda()


def run_prod_rate(args: argparse.Namespace, reporter: Reporter) -> None:
    """
    Description:
    ---------------
        Measure the inner-product error decay rate of the product-preserving
        TurboQuant variant.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
    """
    device = get_device(not args.cpu)
    with timed() as elapsed:
        dimension = args.synthetic_dim
        num_pairs = max(128, min(args.synthetic_n, 1024))
        x = normalized_random_vectors(
            num_pairs,
            dimension,
            device,
            seed=args.seed + 404,
        )
        y = normalized_random_vectors(
            num_pairs,
            dimension,
            device,
            seed=args.seed + 405,
        )
        true_ip = (x * y).sum(dim=-1)
        rows = []
        for bits in [int(value) for value in args.bits if int(value) >= 1]:
            squared_errors = []
            for trial in range(max(1, min(args.prod_rate_trials, 8))):
                xq = turboquant_prod_reconstruct(
                    x,
                    bits=bits,
                    block_size=args.block_size,
                    seed=args.seed + 40_000 + 97 * bits + trial,
                )
                estimate = (xq * y).sum(dim=-1)
                squared_errors.append(
                    ((estimate - true_ip) ** 2).detach().float().cpu()
                )
            error = float(torch.stack(squared_errors).mean())
            theory_order = (
                float((y.norm(dim=-1) ** 2).mean().cpu()) / dimension
            ) * (4.0 ** (-max(bits - 1, 0)))
            rows.append(
                {
                    "bits": bits,
                    "inner_product_mse": error,
                    "order_proxy_norm_y2_over_d_times_4^-(b-1)": theory_order,
                    "constant_factor_proxy": error / max(theory_order, 1e-30),
                }
            )
        bit_arr = np.array([row["bits"] for row in rows], dtype=np.float64)
        log2_arr = np.log2(
            np.array(
                [row["inner_product_mse"] for row in rows],
                dtype=np.float64,
            )
            + 1e-300
        )
        slope = (
            float(np.polyfit(bit_arr, log2_arr, deg=1)[0])
            if len(rows) >= 2
            else float("nan")
        )
        metrics = {
            "dimension": dimension,
            "n_pairs": num_pairs,
            "rows": rows,
            "log2_ip_error_slope_per_bit": slope,
            "target_slope_rough": -2.0,
        }
        reporter.add(
            ExperimentResult(
                name="turboquant_prod_inner_product_rate",
                hypothesis=(
                    "TurboQuant-prod inner-product error decays "
                    "exponentially in the MSE-stage bit-width."
                ),
                status="PASS" if slope < -1.2 else "WARN",
                metrics=metrics,
                notes=(
                    "The theoretical paper bound is asymptotic; this "
                    "pure-PyTorch QJL implementation uses finite d and "
                    "finite trials."
                ),
                seconds=elapsed(),
            )
        )
        cleanup_cuda()
