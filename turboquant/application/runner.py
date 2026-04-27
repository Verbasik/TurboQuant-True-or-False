from __future__ import annotations

# Standard library imports
import argparse
import json
import traceback
import warnings
from typing import Any, Optional, Tuple

# Third-party imports
import torch

# Local application imports
from turboquant.application.model import (
    run_kv_memory_accounting,
    run_kv_proxy,
    run_longbench,
    run_needle,
    run_throughput,
)
from turboquant.application.retrieval import run_ann
from turboquant.application.theory import (
    run_inner_product_bias,
    run_mse_rate,
    run_prod_rate,
    run_rotation_validation,
    run_toy_examples,
)
from turboquant.domain.models import ExperimentResult, QwenKVConfig
from turboquant.infrastructure.qwen import (
    get_qwen_kv_config,
    load_qwen_model_and_tokenizer,
    model_device,
)
from turboquant.infrastructure.reporting import Reporter
from turboquant.infrastructure.runtime import cuda_info, model_attention_name


def run(args: argparse.Namespace) -> None:
    """
    Description:
    ---------------
        Orchestrate the selected TurboQuant experiment suite from the parsed
        command-line arguments.

    Args:
    ---------------
        args: Parsed command-line arguments
    """
    reporter = Reporter(args.out_dir)

    print("Runtime:", json.dumps(cuda_info(), indent=2, ensure_ascii=False))
    if torch.cuda.is_available() and not args.cpu:
        total_gib = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
        )
        if total_gib < 90:
            warnings.warn(
                "Detected GPU memory is "
                f"{total_gib:.1f} GiB; Qwen3.6-27B full run was requested "
                "for a 96 GB class GPU."
            )

    if (
        args.suite in {"model", "all", "stress"}
        and not args.no_load_model
        and not args.load_model
    ):
        print(
            "Model-backed experiments requested by suite, but --load_model "
            "is not set; using config or synthetic fallbacks."
        )

    model, tokenizer = _load_model_if_requested(args, reporter)
    _run_theory_suite(args, reporter)
    cfg = _run_kv_suite(args, reporter, model, tokenizer)
    _run_model_suite(args, reporter, cfg, model, tokenizer)
    _run_ann_suite(args, reporter, model, tokenizer)
    reporter.save(args)


def _load_model_if_requested(
    args: argparse.Namespace,
    reporter: Reporter,
) -> Tuple[Optional[Any], Optional[Any]]:
    """
    Description:
    ---------------
        Load the requested model and tokenizer when model-backed execution is
        enabled.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to log load success or failure
    """
    model = None
    tokenizer = None
    if not args.load_model:
        return model, tokenizer

    try:
        model, tokenizer = load_qwen_model_and_tokenizer(args)
    except Exception as exc:
        traceback.print_exc()
        reporter.add(
            ExperimentResult(
                name="qwen_model_load",
                hypothesis=(
                    "Qwen/Qwen3.6-27B can be loaded on the requested "
                    "hardware and software stack."
                ),
                status="FAIL",
                metrics={"model_id": args.model_id, "error": str(exc)},
                notes=(
                    "Subsequent model-backed experiments will be skipped or "
                    "use synthetic fallback."
                ),
            )
        )
        return None, None

    reporter.add(
        ExperimentResult(
            name="qwen_model_load",
            hypothesis=(
                "Qwen/Qwen3.6-27B loads successfully for text-only "
                "experiments."
            ),
            status="PASS",
            metrics={
                "model_id": args.model_id,
                "device": str(model_device(model)),
                "dtype": args.torch_dtype,
                "model_class": getattr(
                    args,
                    "resolved_model_class",
                    "unknown",
                ),
                "requested_attn_implementation": args.attn_implementation,
                "resolved_attn_implementation": getattr(
                    args,
                    "resolved_attn_implementation",
                    model_attention_name(model),
                ),
            },
        )
    )
    return model, tokenizer


def _run_theory_suite(args: argparse.Namespace, reporter: Reporter) -> None:
    """
    Description:
    ---------------
        Run the theory-focused synthetic experiment suite when requested.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
    """
    if args.suite not in {"theory", "all"}:
        return

    run_toy_examples(args, reporter)
    run_rotation_validation(args, reporter)
    run_mse_rate(args, reporter)
    run_inner_product_bias(args, reporter)
    run_prod_rate(args, reporter)


def _run_kv_suite(
    args: argparse.Namespace,
    reporter: Reporter,
    model: Optional[Any],
    tokenizer: Optional[Any],
) -> QwenKVConfig:
    """
    Description:
    ---------------
        Run KV-accounting and KV-proxy experiments when requested.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
        model: Optional loaded model
        tokenizer: Optional loaded tokenizer
    """
    if args.suite in {"kv", "model", "all", "stress"}:
        cfg = run_kv_memory_accounting(args, reporter)
        run_kv_proxy(args, reporter, cfg, model=model, tokenizer=tokenizer)
        return cfg
    return get_qwen_kv_config(args.model_id)


def _run_model_suite(
    args: argparse.Namespace,
    reporter: Reporter,
    cfg: Any,
    model: Optional[Any],
    tokenizer: Optional[Any],
) -> None:
    """
    Description:
    ---------------
        Run model-backed generation diagnostics when requested.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
        cfg: Qwen KV configuration
        model: Optional loaded model
        tokenizer: Optional loaded tokenizer
    """
    if args.suite not in {"model", "all", "stress"}:
        return

    run_needle(args, reporter, cfg, model=model, tokenizer=tokenizer)
    run_longbench(args, reporter, cfg, model=model, tokenizer=tokenizer)
    run_throughput(args, reporter, model=model, tokenizer=tokenizer)


def _run_ann_suite(
    args: argparse.Namespace,
    reporter: Reporter,
    model: Optional[Any],
    tokenizer: Optional[Any],
) -> None:
    """
    Description:
    ---------------
        Run the ANN experiment suite when requested.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
        model: Optional loaded model
        tokenizer: Optional loaded tokenizer
    """
    if args.suite not in {"ann", "all"}:
        return

    if args.suite == "all" and not args.run_ann:
        args.run_ann = True
    run_ann(args, reporter, model=model, tokenizer=tokenizer)
