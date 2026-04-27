from __future__ import annotations

# Standard library imports
import argparse


def parse_args() -> argparse.Namespace:
    """
    Description:
    ---------------
        Build and parse the command-line interface for the TurboQuant
        experiment harness.

    Args:
    ---------------
        None.
    """
    parser = argparse.ArgumentParser(
        description="TurboQuant hypothesis checks on Qwen/Qwen3.6-27B"
    )
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.6-27B")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="runs/turboquant_qwen36",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["all", "theory", "kv", "model", "ann", "stress"],
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--load_model",
        action="store_true",
        help=(
            "Load Qwen model weights for model-backed KV, Needle, "
            "LongBench, and ANN experiments."
        ),
    )
    parser.add_argument(
        "--no_load_model",
        action="store_true",
        help="Force no model loading even if suite=model/all/stress.",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32", "bf16", "fp16", "fp32"],
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="auto",
        help="auto, eager, sdpa, flash_attention_2",
    )
    parser.add_argument(
        "--strict_attention_implementation",
        action="store_true",
        help=(
            "Do not fall back to sdpa or eager if the requested attention "
            "backend fails."
        ),
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help=(
            "Load tokenizer, config, and weights only from the local "
            "Hugging Face cache."
        ),
    )
    parser.add_argument(
        "--datasets_local_files_only",
        action="store_true",
        help=(
            "Do not download datasets; use only local dataset caches and "
            "local directories."
        ),
    )
    parser.add_argument(
        "--block_size",
        type=int,
        default=256,
        help=(
            "Power-of-two quantization and rotation block size; "
            "Qwen3.6 full-attention head_dim is 256."
        ),
    )
    parser.add_argument("--bits", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument(
        "--run_stress",
        action="store_true",
        help=(
            "Also run aggressive diagnostic modes such as 2.5-bit Needle "
            "and LongBench. Stress failures do not fail conservative tests."
        ),
    )

    parser.add_argument("--synthetic_dim", type=int, default=256)
    parser.add_argument("--synthetic_n", type=int, default=4096)
    parser.add_argument("--bias_trials", type=int, default=32)
    parser.add_argument("--prod_rate_trials", type=int, default=4)

    parser.add_argument(
        "--context_lengths",
        type=int,
        nargs="+",
        default=[32768, 131072, 262144],
    )
    parser.add_argument(
        "--kv_effective_bits",
        type=float,
        nargs="+",
        default=[3.5, 2.5],
    )
    parser.add_argument(
        "--quality_effective_bits",
        type=float,
        nargs="+",
        default=[3.5],
        help=(
            "Conservative quality-preserving bit-widths used by default in "
            "Needle and LongBench."
        ),
    )
    parser.add_argument(
        "--stress_effective_bits",
        type=float,
        nargs="+",
        default=[2.5],
        help=(
            "Aggressive diagnostic bit-widths; run with --run_stress or "
            "--suite stress."
        ),
    )
    parser.add_argument("--kv_proxy_seq_len", type=int, default=2048)
    parser.add_argument("--kv_proxy_max_tensors", type=int, default=16)
    parser.add_argument("--kv_proxy_max_vectors", type=int, default=65536)
    parser.add_argument(
        "--fractional_policy",
        type=str,
        default="channel_magnitude",
        choices=["channel_magnitude", "first"],
    )

    parser.add_argument("--needle_context_tokens", type=int, default=8192)
    parser.add_argument("--needle_max_new_tokens", type=int, default=32)
    parser.add_argument("--needle_trials", type=int, default=1)
    parser.add_argument(
        "--needle_positions",
        type=str,
        default="0.5",
        help="Comma-separated insertion depths, for example 0.1,0.5,0.9",
    )
    parser.add_argument(
        "--needle_required_bits",
        type=float,
        nargs="+",
        default=[3.5],
    )
    parser.add_argument(
        "--needle_stress_bits",
        type=float,
        nargs="+",
        default=[2.5],
    )
    parser.add_argument(
        "--needle_required_min_accuracy",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--needle_baseline_min_accuracy",
        type=float,
        default=1.0,
    )
    parser.add_argument("--needle_run_stress", action="store_true")

    parser.add_argument("--run_longbench", action="store_true")
    parser.add_argument(
        "--longbench_configs",
        type=str,
        default="narrativeqa,qasper,hotpotqa",
    )
    parser.add_argument(
        "--longbench_local_dir",
        type=str,
        default="",
        help=(
            "Directory containing LongBench json, jsonl, or parquet files; "
            "preferred for reproducible runs."
        ),
    )
    parser.add_argument(
        "--longbench_download_dir",
        type=str,
        default="",
        help=(
            "Cache directory for manually or snapshot-downloaded LongBench "
            "files. Defaults to out_dir/longbench_data."
        ),
    )
    parser.add_argument(
        "--longbench_hf_repo",
        type=str,
        default="THUDM/LongBench",
    )
    parser.add_argument(
        "--longbench_allow_remote_download",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--longbench_max_examples", type=int, default=6)
    parser.add_argument(
        "--longbench_max_prompt_tokens",
        type=int,
        default=32768,
    )
    parser.add_argument("--longbench_max_new_tokens", type=int, default=64)
    parser.add_argument("--longbench_allowed_drop", type=float, default=0.10)
    parser.add_argument(
        "--longbench_required_bits",
        type=float,
        nargs="+",
        default=[3.5],
    )
    parser.add_argument(
        "--longbench_stress_bits",
        type=float,
        nargs="+",
        default=[2.5],
    )
    parser.add_argument("--longbench_run_stress", action="store_true")

    parser.add_argument("--run_ann", action="store_true")
    parser.add_argument("--ann_use_qwen_embeddings", action="store_true")
    parser.add_argument(
        "--ann_dataset",
        type=str,
        default="dbpedia",
        choices=["dbpedia", "synthetic"],
    )
    parser.add_argument("--ann_text_file", type=str, default="")
    parser.add_argument("--ann_db_size", type=int, default=1024)
    parser.add_argument("--ann_query_size", type=int, default=128)
    parser.add_argument("--ann_k", type=int, default=10)
    parser.add_argument("--ann_synthetic_dim", type=int, default=512)
    parser.add_argument("--ann_project_dim", type=int, default=256)
    parser.add_argument("--ann_embed_batch_size", type=int, default=1)
    parser.add_argument("--ann_embed_max_tokens", type=int, default=256)
    parser.add_argument("--ann_skip_pq", action="store_true")
    parser.add_argument(
        "--ann_required_scalar_bits",
        type=str,
        default="2,3,4",
    )
    parser.add_argument(
        "--ann_pq_index_speedup_threshold",
        type=float,
        default=10.0,
    )
    parser.add_argument("--pq_iters", type=int, default=12)
    parser.add_argument("--pq_max_clusters", type=int, default=256)

    parser.add_argument("--run_throughput", action="store_true")
    parser.add_argument("--throughput_prompt_repeats", type=int, default=64)
    parser.add_argument("--throughput_new_tokens", type=int, default=128)
    parser.add_argument("--throughput_warmup", type=int, default=1)
    parser.add_argument("--throughput_repeats", type=int, default=3)
    parser.add_argument("--throughput_cache_bits", type=str, default="3.5,2.5")
    return parser.parse_args()
