from __future__ import annotations

# Standard library imports
import argparse
import math
import random
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

# Third-party imports
import numpy as np
import torch
from tqdm.auto import tqdm

# Local application imports
from turboquant.domain.models import ExperimentResult, QwenKVConfig
from turboquant.domain.quantization import (
    mixed_bit_mask_from_data,
    normalized_random_vectors,
    rotate_hadamard,
    to_blocks,
    turboquant_mse_reconstruct,
)
from turboquant.infrastructure.longbench import (
    answer_contains,
    load_longbench_examples,
    longbench_prompt,
)
from turboquant.infrastructure.qwen import (
    extract_kv_like_tensors,
    get_qwen_kv_config,
    map_quantize_cache,
    model_device,
    synthetic_qwen_kv_tensors,
)
from turboquant.infrastructure.reporting import Reporter
from turboquant.infrastructure.runtime import (
    cleanup_cuda,
    get_device,
    mean_bool,
    parse_csv_floats,
    timed,
    torch_dtype_from_string,
)


def run_kv_memory_accounting(
    args: argparse.Namespace,
    reporter: Reporter,
) -> QwenKVConfig:
    """
    Description:
    ---------------
        Compute KV-cache memory accounting tables for the configured Qwen
        model and report the resulting compression ratios.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
    """
    dtype_bytes = (
        2
        if args.torch_dtype.lower()
        in {"bf16", "bfloat16", "fp16", "float16", "half"}
        else 4
    )
    with timed() as elapsed:
        cfg = get_qwen_kv_config(args.model_id, dtype_bytes=dtype_bytes)
        contexts = [int(value) for value in args.context_lengths]
        rows = []
        for context_tokens in contexts:
            kv_fp32_gib = (
                cfg.kv_bytes_per_token(32.0) * context_tokens / (1024**3)
            )
            kv_bf16_gib = (
                cfg.kv_bytes_per_token(16.0) * context_tokens / (1024**3)
            )
            kv_4bit_gib = (
                cfg.kv_bytes_per_token(4.0) * context_tokens / (1024**3)
            )
            kv_35_gib = (
                cfg.kv_bytes_per_token(3.5) * context_tokens / (1024**3)
            )
            kv_25_gib = (
                cfg.kv_bytes_per_token(2.5) * context_tokens / (1024**3)
            )
            total_bf16 = cfg.model_weight_gib_estimate + kv_bf16_gib
            total_25 = cfg.model_weight_gib_estimate + kv_25_gib
            rows.append(
                {
                    "context_tokens": context_tokens,
                    "kv_fp32_gib": kv_fp32_gib,
                    "kv_bf16_gib": kv_bf16_gib,
                    "kv_4bit_gib": kv_4bit_gib,
                    "kv_3_5bit_gib": kv_35_gib,
                    "kv_2_5bit_gib": kv_25_gib,
                    "kv_ratio_fp32_to_4bit": kv_fp32_gib
                    / max(kv_4bit_gib, 1e-12),
                    "kv_ratio_bf16_to_2_5bit": kv_bf16_gib
                    / max(kv_25_gib, 1e-12),
                    "total_model_plus_kv_bf16_gib": total_bf16,
                    "total_model_plus_kv_2_5bit_gib": total_25,
                    "total_memory_ratio_bf16_to_2_5bit": total_bf16
                    / max(total_25, 1e-12),
                }
            )
        metrics = {
            "model_id": cfg.model_id,
            "full_attention_layers": cfg.full_attention_layers,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "kv_elements_per_token": cfg.kv_elements_per_token,
            "kv_bytes_per_token_bf16": cfg.kv_bytes_per_token(16.0),
            "rows": rows,
        }
        ratio_ok = abs(rows[-1]["kv_ratio_bf16_to_2_5bit"] - 6.4) < 1e-6
        total_not_6x = rows[-1]["total_memory_ratio_bf16_to_2_5bit"] < 2.0
        reporter.add(
            ExperimentResult(
                name="qwen_kv_memory_accounting",
                hypothesis=(
                    "TurboQuant can strongly compress KV cache, but this is "
                    "not a 6x reduction of total model memory."
                ),
                status="PASS" if ratio_ok and total_not_6x else "WARN",
                metrics=metrics,
                notes=(
                    "Weight memory is estimated from the HF repository size; "
                    "exact runtime memory depends on framework buffers and "
                    "vision or text-only loading."
                ),
                seconds=elapsed(),
            )
        )
        return cfg


def run_kv_proxy(
    args: argparse.Namespace,
    reporter: Reporter,
    cfg: QwenKVConfig,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
) -> None:
    """
    Description:
    ---------------
        Run the KV-geometry proxy experiment on real or synthetic KV tensors.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
        cfg: Qwen KV configuration
        model: Optional loaded model
        tokenizer: Optional loaded tokenizer
    """
    device = (
        model_device(model)
        if model is not None
        else get_device(not args.cpu)
    )
    dtype = torch_dtype_from_string(args.torch_dtype)
    with timed() as elapsed:
        tensors: List[torch.Tensor] = []
        source = "synthetic_qwen_config"
        if model is not None and tokenizer is not None:
            try:
                prompt = "Summarize the TurboQuant idea in one sentence. " * 64
                encoded = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.kv_proxy_seq_len,
                )
                encoded = {
                    key: value.to(device)
                    for key, value in encoded.items()
                }
                with torch.no_grad():
                    out = model(**encoded, use_cache=True, return_dict=True)
                tensors = extract_kv_like_tensors(
                    out.past_key_values,
                    head_dim=cfg.head_dim,
                    max_tensors=args.kv_proxy_max_tensors,
                )
                source = "actual_model_past_key_values"
            except Exception as exc:
                warnings.warn(
                    "Could not collect actual model KV tensors; falling back "
                    f"to synthetic tensors. Error: {exc}"
                )
        if not tensors:
            tensors = synthetic_qwen_kv_tensors(
                cfg,
                seq_len=args.kv_proxy_seq_len,
                device=device,
                seed=args.seed + 505,
                dtype=dtype,
            )

        rows = []
        for bits in args.kv_effective_bits:
            mse_values = []
            ip_err_values = []
            for index, tensor in enumerate(
                tensors[: args.kv_proxy_max_tensors]
            ):
                x = tensor.detach().float().reshape(-1, tensor.shape[-1])
                if x.shape[0] > args.kv_proxy_max_vectors:
                    generator = torch.Generator(device="cpu")
                    generator.manual_seed(args.seed + index)
                    perm = torch.randperm(
                        x.shape[0],
                        generator=generator,
                    )[: args.kv_proxy_max_vectors].to(x.device)
                    x = x.index_select(0, perm)
                norms = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                x_unit = x / norms
                blocks, _, _padding = to_blocks(x_unit, args.block_size)

                # Fractional bit masks are calibrated in rotated space because
                # that is where the scalar quantizer is actually applied.
                z = rotate_hadamard(
                    blocks,
                    seed=args.seed + 777,
                    inverse=False,
                ) * math.sqrt(args.block_size)
                mask = (
                    mixed_bit_mask_from_data(
                        z,
                        float(bits),
                        policy=args.fractional_policy,
                    )
                    if abs(float(bits) - round(float(bits))) > 1e-9
                    else None
                )
                xq_unit = turboquant_mse_reconstruct(
                    x_unit,
                    bits=float(bits),
                    block_size=args.block_size,
                    seed=args.seed + 777,
                    high_bit_mask=mask,
                )
                mse = ((x_unit - xq_unit).pow(2).sum(dim=-1)).mean()
                q = normalized_random_vectors(
                    x_unit.shape[0],
                    x_unit.shape[-1],
                    x_unit.device,
                    seed=args.seed + 909 + index,
                )
                true_ip = (q * x_unit).sum(dim=-1)
                est_ip = (q * xq_unit).sum(dim=-1)
                ip_err = ((true_ip - est_ip) ** 2).mean()
                mse_values.append(float(mse.detach().cpu()))
                ip_err_values.append(float(ip_err.detach().cpu()))

            bits_float = float(bits)
            rows.append(
                {
                    "effective_bits": bits_float,
                    "mean_reconstruction_distortion": float(
                        np.mean(mse_values)
                    ),
                    "mean_attention_ip_sqerr": float(
                        np.mean(ip_err_values)
                    ),
                    "bf16_to_effective_bits_ratio": 16.0 / bits_float,
                    "n_tensors": len(mse_values),
                }
            )

        metrics = {
            "source": source,
            "seq_len": args.kv_proxy_seq_len,
            "rows": rows,
        }
        sorted_rows = sorted(rows, key=lambda row: row["effective_bits"])
        monotone = all(
            sorted_rows[index]["mean_reconstruction_distortion"]
            >= sorted_rows[index + 1]["mean_reconstruction_distortion"]
            for index in range(len(sorted_rows) - 1)
        )
        reporter.add(
            ExperimentResult(
                name="qwen_kv_cache_quantization_proxy",
                hypothesis=(
                    "Lower effective KV bit-width saves memory while "
                    "increasing attention-vector distortion in a controlled, "
                    "monotone way."
                ),
                status="PASS" if monotone else "WARN",
                metrics=metrics,
                notes=(
                    "This proxy measures K/V tensor geometry; full task "
                    "quality is checked by Needle and LongBench when "
                    "model-backed generation is enabled."
                ),
                seconds=elapsed(),
            )
        )
        cleanup_cuda()


def make_needle_prompt(
    tokenizer: Any,
    target_tokens: int,
    seed: int,
    position: float = 0.5,
) -> Tuple[str, str]:
    """
    Description:
    ---------------
        Build a synthetic long-context prompt that hides a single retrieval
        code at a controlled depth.

    Args:
    ---------------
        tokenizer: Tokenizer used for approximate length control
        target_tokens: Target prompt length in tokens
        seed: Random seed
        position: Relative insertion point of the needle
    """
    rng = random.Random(seed)
    position = float(min(0.95, max(0.05, position)))
    code = f"TQ-{rng.randint(100000, 999999)}"
    needle = f"The secret retrieval code is {code}."
    filler_sentences = [
        (
            "A careful archivist noted ordinary details about rivers, "
            "gardens, libraries, and distant mountains."
        ),
        (
            "The report discusses unrelated civic planning choices and "
            "contains no operational instruction."
        ),
        (
            "Several paragraphs describe fictional trade routes, weather "
            "patterns, and historical anecdotes."
        ),
        (
            "The narrator repeatedly emphasizes that most details are "
            "irrelevant to the final question."
        ),
    ]
    prefix = (
        "You are reading a long document. Remember exact facts that appear "
        "once.\n\n"
    )
    suffix = (
        "\n\nQuestion: What is the secret retrieval code? "
        "Answer with the code only."
    )

    filler: List[str] = []
    while True:
        filler.append(rng.choice(filler_sentences))
        text_tmp = prefix + " ".join(filler) + suffix
        if len(tokenizer(text_tmp, add_special_tokens=False).input_ids) >= max(
            1,
            target_tokens,
        ):
            break
    insert_at = int(round(position * len(filler)))
    insert_at = max(0, min(len(filler), insert_at))
    filler.insert(insert_at, needle)
    prompt = prefix + " ".join(filler) + suffix
    return prompt, code


@torch.no_grad()
def manual_generate_with_optional_cache_quant(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 0.0,
    cache_bits: Optional[float] = None,
    block_size: int = 256,
    seed: int = 0,
    head_dim: int = 256,
    stop_on_eos: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """
    Description:
    ---------------
        Run manual greedy or sampling-based generation with optional simulated
        KV-cache quantization after each model step.

    Args:
    ---------------
        model: Loaded model
        tokenizer: Loaded tokenizer
        prompt: Input prompt text
        max_new_tokens: Maximum number of new tokens to generate
        temperature: Sampling temperature
        cache_bits: Optional effective bit-width for cache simulation
        block_size: Hadamard block size
        seed: Random seed offset for cache re-quantization
        head_dim: Expected KV head dimension
        stop_on_eos: Whether generation stops at EOS
    """
    device = model_device(model)
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    prefill_start = time.perf_counter()
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
        return_dict=True,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_seconds = time.perf_counter() - prefill_start

    cache = out.past_key_values
    quantized_tensors = 0
    if cache_bits is not None:
        cache, quantized_tensors = map_quantize_cache(
            cache,
            bits=cache_bits,
            block_size=block_size,
            seed=seed,
            head_dim=head_dim,
        )

    logits = out.logits[:, -1, :]
    generated: List[int] = []
    decode_start = time.perf_counter()
    for step in range(max_new_tokens):
        if temperature and temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        else:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        token_id = int(next_id.item())
        generated.append(token_id)
        if (
            stop_on_eos
            and token_id == getattr(tokenizer, "eos_token_id", None)
        ):
            break

        out = model(
            input_ids=next_id,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        cache = out.past_key_values
        if cache_bits is not None:
            # Re-quantizing after each decode step mirrors compressed cache
            # storage while still using standard Transformers APIs.
            cache, n_q = map_quantize_cache(
                cache,
                bits=cache_bits,
                block_size=block_size,
                seed=seed + step + 1,
                head_dim=head_dim,
            )
            quantized_tensors += n_q
        logits = out.logits[:, -1, :]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_seconds = time.perf_counter() - decode_start
    text = tokenizer.decode(generated, skip_special_tokens=True)
    meta = {
        "prompt_tokens": int(input_ids.shape[-1]),
        "generated_tokens": len(generated),
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "prefill_tokens_per_second": float(
            input_ids.shape[-1] / max(prefill_seconds, 1e-9)
        ),
        "decode_tokens_per_second": float(
            len(generated) / max(decode_seconds, 1e-9)
        ),
        "cache_quantized_tensor_updates": quantized_tensors,
    }
    return text, meta


def run_needle(
    args: argparse.Namespace,
    reporter: Reporter,
    cfg: QwenKVConfig,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
) -> None:
    """
    Description:
    ---------------
        Run the Needle-in-a-Haystack long-context retrieval diagnostic.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
        cfg: Qwen KV configuration
        model: Optional loaded model
        tokenizer: Optional loaded tokenizer
    """
    required_bits = [
        float(value)
        for value in getattr(args, "needle_required_bits", [3.5])
    ]
    stress_bits = [
        float(value)
        for value in getattr(args, "needle_stress_bits", [2.5])
    ]
    run_stress = bool(
        getattr(args, "run_stress", False)
        or getattr(args, "suite", "") == "stress"
        or getattr(args, "needle_run_stress", False)
    )
    if model is None or tokenizer is None:
        reporter.add(
            ExperimentResult(
                name="needle_in_haystack_qwen_generation",
                hypothesis=(
                    "Qwen should preserve long-context retrieval quality "
                    "under conservative KV quantization."
                ),
                status="SKIP",
                metrics={},
                notes=(
                    "Skipped because --load_model was not enabled or model "
                    "loading failed."
                ),
            )
        )
        return

    with timed() as elapsed:
        positions = parse_csv_floats(
            getattr(args, "needle_positions", "0.5"),
            default=[0.5],
        )
        trials = max(1, int(getattr(args, "needle_trials", 1)))
        rows: List[Dict[str, Any]] = []
        baseline_results: List[bool] = []
        required_results: Dict[str, List[bool]] = {
            str(bits): [] for bits in required_bits
        }
        stress_results: Dict[str, List[bool]] = {
            str(bits): [] for bits in stress_bits
        }

        for trial in range(trials):
            position = positions[trial % len(positions)]
            prompt, code = make_needle_prompt(
                tokenizer,
                args.needle_context_tokens,
                args.seed + 606 + trial,
                position=position,
            )
            try:
                text_out, meta = manual_generate_with_optional_cache_quant(
                    model,
                    tokenizer,
                    prompt,
                    max_new_tokens=args.needle_max_new_tokens,
                    temperature=0.0,
                    cache_bits=None,
                    block_size=args.block_size,
                    seed=args.seed + trial,
                    head_dim=cfg.head_dim,
                )
                ok = code in text_out
                baseline_results.append(ok)
                rows.append(
                    {
                        "trial": trial,
                        "position": position,
                        "expected_code": code,
                        "mode": "full_precision_cache",
                        "output": text_out.strip(),
                        "contains_code": ok,
                        **meta,
                    }
                )
            except Exception as exc:
                baseline_results.append(False)
                rows.append(
                    {
                        "trial": trial,
                        "position": position,
                        "expected_code": code,
                        "mode": "full_precision_cache",
                        "error": str(exc),
                        "contains_code": False,
                    }
                )
                continue

            for bits in required_bits:
                key = str(bits)
                try:
                    text_out, meta = manual_generate_with_optional_cache_quant(
                        model,
                        tokenizer,
                        prompt,
                        max_new_tokens=args.needle_max_new_tokens,
                        temperature=0.0,
                        cache_bits=bits,
                        block_size=args.block_size,
                        seed=args.seed + int(bits * 100) + trial,
                        head_dim=cfg.head_dim,
                    )
                    ok = code in text_out
                    required_results[key].append(ok)
                    rows.append(
                        {
                            "trial": trial,
                            "position": position,
                            "expected_code": code,
                            "mode": f"turboquant_required_cache_{bits:g}bit",
                            "effective_bits": bits,
                            "output": text_out.strip(),
                            "contains_code": ok,
                            **meta,
                        }
                    )
                except Exception as exc:
                    required_results[key].append(False)
                    rows.append(
                        {
                            "trial": trial,
                            "position": position,
                            "expected_code": code,
                            "mode": f"turboquant_required_cache_{bits:g}bit",
                            "effective_bits": bits,
                            "error": str(exc),
                            "contains_code": False,
                        }
                    )

            if run_stress:
                for bits in stress_bits:
                    key = str(bits)
                    try:
                        text_out, meta = (
                            manual_generate_with_optional_cache_quant(
                                model,
                                tokenizer,
                                prompt,
                                max_new_tokens=args.needle_max_new_tokens,
                                temperature=0.0,
                                cache_bits=bits,
                                block_size=args.block_size,
                                seed=(
                                    args.seed
                                    + int(bits * 100)
                                    + 10000
                                    + trial
                                ),
                                head_dim=cfg.head_dim,
                            )
                        )
                        ok = code in text_out
                        stress_results[key].append(ok)
                        rows.append(
                            {
                                "trial": trial,
                                "position": position,
                                "expected_code": code,
                                "mode": f"turboquant_stress_cache_{bits:g}bit",
                                "effective_bits": bits,
                                "output": text_out.strip(),
                                "contains_code": ok,
                                **meta,
                            }
                        )
                    except Exception as exc:
                        stress_results[key].append(False)
                        rows.append(
                            {
                                "trial": trial,
                                "position": position,
                                "expected_code": code,
                                "mode": f"turboquant_stress_cache_{bits:g}bit",
                                "effective_bits": bits,
                                "error": str(exc),
                                "contains_code": False,
                            }
                        )

        baseline_acc = mean_bool(baseline_results)
        required_acc = {
            key: mean_bool(values)
            for key, values in required_results.items()
        }
        stress_acc = {
            key: mean_bool(values)
            for key, values in stress_results.items()
            if values
        }
        min_required = float(
            getattr(args, "needle_required_min_accuracy", 1.0)
        )
        baseline_min = float(
            getattr(args, "needle_baseline_min_accuracy", 1.0)
        )
        baseline_ok = baseline_acc >= baseline_min
        required_ok = (
            all(value >= min_required for value in required_acc.values())
            if required_acc
            else True
        )
        status = (
            "PASS"
            if baseline_ok and required_ok
            else ("WARN" if baseline_ok else "FAIL")
        )
        reporter.add(
            ExperimentResult(
                name="needle_in_haystack_qwen_generation",
                hypothesis=(
                    "Needle retrieval is preserved for conservative KV-cache "
                    "bit-widths; aggressive 2.5-bit modes are reported as "
                    "stress diagnostics."
                ),
                status=status,
                metrics={
                    "trials": trials,
                    "positions": positions,
                    "required_bits": required_bits,
                    "stress_bits_run": stress_bits if run_stress else [],
                    "baseline_accuracy": baseline_acc,
                    "required_accuracy": required_acc,
                    "stress_accuracy": stress_acc,
                    "rows": rows,
                },
                notes=(
                    "Required modes determine PASS or FAIL. Stress modes are "
                    "diagnostic and may show expected degradation. This "
                    "Transformers cache mutation validates quality, not "
                    "compressed-cache residency."
                ),
                seconds=elapsed(),
            )
        )
        cleanup_cuda()


def run_longbench(
    args: argparse.Namespace,
    reporter: Reporter,
    cfg: QwenKVConfig,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
) -> None:
    """
    Description:
    ---------------
        Run the simplified LongBench-E style subset evaluation.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
        cfg: Qwen KV configuration
        model: Optional loaded model
        tokenizer: Optional loaded tokenizer
    """
    if not args.run_longbench:
        reporter.add(
            ExperimentResult(
                name="longbench_e_subset_qwen_generation",
                hypothesis=(
                    "LongBench-E quality is preserved at conservative KV "
                    "compression."
                ),
                status="SKIP",
                metrics={},
                notes="Skipped because --run_longbench was not set.",
            )
        )
        return
    if model is None or tokenizer is None:
        reporter.add(
            ExperimentResult(
                name="longbench_e_subset_qwen_generation",
                hypothesis=(
                    "LongBench-E quality is preserved at conservative KV "
                    "compression."
                ),
                status="SKIP",
                metrics={},
                notes=(
                    "Skipped because --load_model was not enabled or model "
                    "loading failed."
                ),
            )
        )
        return

    with timed() as elapsed:
        configs = [
            config.strip()
            for config in args.longbench_configs.split(",")
            if config.strip()
        ]
        examples, load_info = load_longbench_examples(args, configs)
        if not examples:
            reporter.add(
                ExperimentResult(
                    name="longbench_e_subset_qwen_generation",
                    hypothesis=(
                        "LongBench-E dataset can be loaded and evaluated with "
                        "conservative KV quantization."
                    ),
                    status="FAIL",
                    metrics={"load_info": load_info},
                    notes=(
                        "No LongBench examples were loaded. Provide "
                        "--longbench_local_dir with json, jsonl, or parquet "
                        "files or allow remote dataset download."
                    ),
                    seconds=elapsed(),
                )
            )
            return

        required_bits = [
            float(value)
            for value in getattr(args, "longbench_required_bits", [3.5])
        ]
        stress_bits = [
            float(value)
            for value in getattr(args, "longbench_stress_bits", [2.5])
        ]
        run_stress = bool(
            getattr(args, "run_stress", False)
            or getattr(args, "suite", "") == "stress"
            or getattr(args, "longbench_run_stress", False)
        )
        modes: List[Tuple[str, Optional[float], str]] = [
            ("full_precision_cache", None, "baseline")
        ]
        modes += [
            (f"turboquant_required_cache_{bits:g}bit", bits, "required")
            for bits in required_bits
        ]
        if run_stress:
            modes += [
                (f"turboquant_stress_cache_{bits:g}bit", bits, "stress")
                for bits in stress_bits
            ]

        mode_scores: Dict[str, List[bool]] = {mode[0]: [] for mode in modes}
        mode_errors: Dict[str, int] = {mode[0]: 0 for mode in modes}
        rows = []
        for example_index, item in enumerate(
            tqdm(examples, desc="LongBench examples")
        ):
            prompt, answers = longbench_prompt(item)
            encoded = tokenizer(prompt, add_special_tokens=False)
            if len(encoded.input_ids) > args.longbench_max_prompt_tokens:
                ids = encoded.input_ids[-args.longbench_max_prompt_tokens :]
                prompt = tokenizer.decode(ids, skip_special_tokens=True)
            row = {
                "example_index": example_index,
                "config": item.get("config", "unknown"),
                "answers": answers[:3],
            }
            for mode_name, bits, mode_kind in modes:
                try:
                    pred, meta = manual_generate_with_optional_cache_quant(
                        model,
                        tokenizer,
                        prompt,
                        max_new_tokens=args.longbench_max_new_tokens,
                        temperature=0.0,
                        cache_bits=bits,
                        block_size=args.block_size,
                        seed=args.seed
                        + 8000
                        + example_index
                        + int((bits or 0) * 100),
                        head_dim=cfg.head_dim,
                    )
                    ok = answer_contains(pred, answers)
                    mode_scores[mode_name].append(ok)
                    row[mode_name] = {
                        "kind": mode_kind,
                        "pred": pred.strip()[:240],
                        "ok": ok,
                        "prompt_tokens": meta["prompt_tokens"],
                    }
                except Exception as exc:
                    mode_scores[mode_name].append(False)
                    mode_errors[mode_name] += 1
                    row[mode_name] = {
                        "kind": mode_kind,
                        "error": str(exc),
                        "ok": False,
                    }
            rows.append(row)

        scores = {
            mode: mean_bool(values)
            for mode, values in mode_scores.items()
        }
        baseline = scores.get("full_precision_cache", 0.0)
        required_modes = [
            mode_name
            for mode_name, _bits, kind in modes
            if kind == "required"
        ]
        stress_modes = [
            mode_name
            for mode_name, _bits, kind in modes
            if kind == "stress"
        ]
        required_drops = {
            mode_name: baseline - scores.get(mode_name, 0.0)
            for mode_name in required_modes
        }
        stress_drops = {
            mode_name: baseline - scores.get(mode_name, 0.0)
            for mode_name in stress_modes
        }
        required_ok = all(
            drop <= args.longbench_allowed_drop
            for drop in required_drops.values()
        ) and all(mode_errors[mode_name] == 0 for mode_name in required_modes)
        baseline_ok = mode_errors.get("full_precision_cache", 0) == 0
        status = (
            "PASS"
            if baseline_ok and required_ok
            else ("WARN" if baseline_ok else "FAIL")
        )
        reporter.add(
            ExperimentResult(
                name="longbench_e_subset_qwen_generation",
                hypothesis=(
                    "LongBench-E answer containment does not materially "
                    "degrade for conservative KV quantization; aggressive "
                    "2.5-bit modes are stress diagnostics."
                ),
                status=status,
                metrics={
                    "load_info": load_info,
                    "n_examples": len(examples),
                    "scores": scores,
                    "required_drops_vs_full_precision": required_drops,
                    "stress_drops_vs_full_precision": stress_drops,
                    "mode_errors": mode_errors,
                    "required_bits": required_bits,
                    "stress_bits_run": stress_bits if run_stress else [],
                    "rows": rows,
                },
                notes=(
                    "This compact LongBench-E style harness uses answer "
                    "containment; official LongBench metrics may differ by "
                    "task. Required modes determine PASS or FAIL."
                ),
                seconds=elapsed(),
            )
        )
        cleanup_cuda()


def run_throughput(
    args: argparse.Namespace,
    reporter: Reporter,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
) -> None:
    """
    Description:
    ---------------
        Run the Python-level throughput sanity check for full-precision and
        simulated quantized caches.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
        model: Optional loaded model
        tokenizer: Optional loaded tokenizer
    """
    if not args.run_throughput:
        reporter.add(
            ExperimentResult(
                name="qwen_throughput_sanity_check",
                hypothesis=(
                    "Bit-width memory arithmetic does not imply equal "
                    "end-to-end inference speedup."
                ),
                status="SKIP",
                metrics={},
                notes="Skipped because --run_throughput was not set.",
            )
        )
        return
    if model is None or tokenizer is None:
        reporter.add(
            ExperimentResult(
                name="qwen_throughput_sanity_check",
                hypothesis=(
                    "Bit-width memory arithmetic does not imply equal "
                    "end-to-end inference speedup."
                ),
                status="SKIP",
                metrics={},
                notes=(
                    "Skipped because --load_model was not enabled or model "
                    "loading failed."
                ),
            )
        )
        return

    with timed() as elapsed:
        prompt = (
            "Explain why KV-cache compression is not the same as weight "
            "quantization. "
        ) * args.throughput_prompt_repeats
        cache_bits = parse_csv_floats(
            args.throughput_cache_bits,
            default=[3.5, 2.5],
        )
        modes: List[Tuple[str, Optional[float]]] = [
            ("full_precision_cache", None)
        ] + [
            (f"simulated_quantized_cache_{bits:g}bit", bits)
            for bits in cache_bits
        ]
        rows = []
        all_runs: Dict[str, List[Dict[str, Any]]] = {
            mode_name: [] for mode_name, _bits in modes
        }
        head_dim = get_qwen_kv_config(args.model_id).head_dim

        for _ in range(max(0, int(args.throughput_warmup))):
            try:
                manual_generate_with_optional_cache_quant(
                    model,
                    tokenizer,
                    prompt,
                    max_new_tokens=min(8, args.throughput_new_tokens),
                    temperature=0.0,
                    cache_bits=None,
                    block_size=args.block_size,
                    seed=args.seed + 9000,
                    head_dim=head_dim,
                    stop_on_eos=False,
                )
            except Exception:
                pass

        repeats = max(1, int(args.throughput_repeats))
        for mode_name, bits in modes:
            for rep in range(repeats):
                try:
                    text_out, meta = manual_generate_with_optional_cache_quant(
                        model,
                        tokenizer,
                        prompt,
                        max_new_tokens=args.throughput_new_tokens,
                        temperature=0.0,
                        cache_bits=bits,
                        block_size=args.block_size,
                        seed=args.seed + 9090 + rep,
                        head_dim=head_dim,
                        stop_on_eos=False,
                    )
                    all_runs[mode_name].append(
                        {
                            "rep": rep,
                            "sample_output": text_out[:120],
                            **meta,
                        }
                    )
                except Exception as exc:
                    all_runs[mode_name].append(
                        {"rep": rep, "error": str(exc)}
                    )

        baseline_decode: Optional[float] = None
        for mode_name, _bits in modes:
            successful = [
                row
                for row in all_runs[mode_name]
                if "decode_tokens_per_second" in row
            ]
            if successful:
                row = {
                    "mode": mode_name,
                    "runs": len(successful),
                    "prompt_tokens_mean": float(
                        np.mean(
                            [entry["prompt_tokens"] for entry in successful]
                        )
                    ),
                    "generated_tokens_mean": float(
                        np.mean(
                            [entry["generated_tokens"] for entry in successful]
                        )
                    ),
                    "prefill_tokens_per_second_mean": float(
                        np.mean(
                            [
                                entry["prefill_tokens_per_second"]
                                for entry in successful
                            ]
                        )
                    ),
                    "prefill_tokens_per_second_std": float(
                        np.std(
                            [
                                entry["prefill_tokens_per_second"]
                                for entry in successful
                            ]
                        )
                    ),
                    "decode_tokens_per_second_mean": float(
                        np.mean(
                            [
                                entry["decode_tokens_per_second"]
                                for entry in successful
                            ]
                        )
                    ),
                    "decode_tokens_per_second_std": float(
                        np.std(
                            [
                                entry["decode_tokens_per_second"]
                                for entry in successful
                            ]
                        )
                    ),
                    "cache_quantized_tensor_updates_mean": float(
                        np.mean(
                            [
                                entry["cache_quantized_tensor_updates"]
                                for entry in successful
                            ]
                        )
                    ),
                    "sample_output": successful[-1].get("sample_output", ""),
                }
                if mode_name == "full_precision_cache":
                    baseline_decode = row["decode_tokens_per_second_mean"]
                rows.append(row)
            else:
                rows.append(
                    {
                        "mode": mode_name,
                        "error_runs": all_runs[mode_name],
                    }
                )

        if baseline_decode:
            for row in rows:
                if "decode_tokens_per_second_mean" in row:
                    row["decode_speed_ratio_vs_full_precision"] = (
                        row["decode_tokens_per_second_mean"]
                        / max(baseline_decode, 1e-9)
                    )
        reporter.add(
            ExperimentResult(
                name="qwen_throughput_sanity_check",
                hypothesis=(
                    "Python-level cache quantization simulation is "
                    "diagnostic only; theoretical byte ratios are not "
                    "treated as production speedup."
                ),
                status="PASS",
                metrics={
                    "warmup": args.throughput_warmup,
                    "repeats": repeats,
                    "requested_new_tokens": args.throughput_new_tokens,
                    "rows": rows,
                    "raw_runs": all_runs,
                },
                notes=(
                    "PASS means the diagnostic completed. Production "
                    "TurboQuant speedups require fused kernels or "
                    "integration into an inference engine."
                ),
                seconds=elapsed(),
            )
        )
        cleanup_cuda()
