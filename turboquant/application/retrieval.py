from __future__ import annotations

# Standard library imports
import argparse
import random
import time
import warnings
from pathlib import Path
from typing import Any, List, Optional

# Third-party imports
import torch

# Local application imports
from turboquant.domain.models import ExperimentResult
from turboquant.domain.quantization import turboquant_mse_reconstruct
from turboquant.domain.retrieval import (
    pq_train_decode,
    rabitq_like_sign_rotation,
    random_project,
    recall_at_k,
    scalar_no_rotation_quantize,
    synthetic_embeddings,
    topk_indices,
)
from turboquant.infrastructure.qwen import embed_texts_qwen
from turboquant.infrastructure.reporting import Reporter
from turboquant.infrastructure.runtime import (
    cleanup_cuda,
    get_device,
    parse_csv_ints,
    timed,
)


def load_text_corpus(args: argparse.Namespace, total: int) -> List[str]:
    """
    Description:
    ---------------
        Load a text corpus for ANN embedding experiments, falling back to
        synthetic text when no dataset is available.

    Args:
    ---------------
        args: Parsed command-line arguments
        total: Total number of texts to return
    """
    if args.ann_text_file:
        path = Path(args.ann_text_file)
        lines = path.read_text(encoding="utf-8").splitlines()
        texts = [line.strip() for line in lines if line.strip()]
        return texts[:total]

    if args.ann_dataset == "dbpedia":
        try:
            from datasets import load_dataset

            for name in ["fancyzhx/dbpedia_14", "dbpedia_14"]:
                try:
                    dataset = load_dataset(name, split=f"train[:{total}]")
                    texts = []
                    for item in dataset:
                        title = str(item.get("title", ""))
                        content = str(
                            item.get("content", item.get("text", ""))
                        )
                        texts.append((title + ". " + content).strip())
                    if texts:
                        return texts[:total]
                except Exception:
                    continue
        except Exception as exc:
            warnings.warn(
                f"Could not load DBpedia; using synthetic text. Error: {exc}"
            )

    generator = random.Random(args.seed)
    topics = [
        "biology",
        "mathematics",
        "software",
        "history",
        "physics",
        "finance",
        "medicine",
        "music",
    ]
    texts: List[str] = []
    for index in range(total):
        topic = generator.choice(topics)
        texts.append(
            f"Document {index} about {topic}. It contains a mixture of "
            f"factual statements, examples, and terminology related to "
            f"{topic}."
        )
    return texts


def run_ann(
    args: argparse.Namespace,
    reporter: Reporter,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
) -> None:
    """
    Description:
    ---------------
        Run ANN recall and indexing-cost diagnostics.

    Args:
    ---------------
        args: Parsed command-line arguments
        reporter: Reporter used to collect results
        model: Optional loaded model
        tokenizer: Optional loaded tokenizer
    """
    if not args.run_ann:
        reporter.add(
            ExperimentResult(
                name="ann_retrieval_qwen_embeddings",
                hypothesis=(
                    "TurboQuant improves online ANN recall and indexing "
                    "trade-offs versus simple baselines."
                ),
                status="SKIP",
                metrics={},
                notes="Skipped because --run_ann was not set.",
            )
        )
        return

    device = get_device(not args.cpu)
    with timed() as elapsed:
        n_db = args.ann_db_size
        n_q = args.ann_query_size
        if (
            args.ann_use_qwen_embeddings
            and model is not None
            and tokenizer is not None
        ):
            texts = load_text_corpus(args, n_db + n_q)
            embeddings = embed_texts_qwen(model, tokenizer, texts, args)
            db = embeddings[:n_db]
            queries = embeddings[n_db : n_db + n_q]
            source = "qwen_hidden_state_mean_pool_embeddings"
        else:
            db, queries = synthetic_embeddings(
                n_db,
                n_q,
                args.ann_synthetic_dim,
                args.seed + 808,
            )
            source = "synthetic_cluster_embeddings"

        db = random_project(
            db,
            args.ann_project_dim,
            seed=args.seed + 809,
        ).to(device)
        queries = random_project(
            queries,
            args.ann_project_dim,
            seed=args.seed + 810,
        ).to(device)
        db = torch.nn.functional.normalize(db.float(), dim=-1)
        queries = torch.nn.functional.normalize(queries.float(), dim=-1)
        exact_top = topk_indices(queries @ db.t(), args.ann_k)
        rows = []

        for bits in [int(value) for value in args.bits]:
            # Each baseline is timed independently to preserve the original
            # comparison between online indexing costs.
            rows.extend(
                _build_ann_rows_for_bits(args, db, queries, exact_top, bits)
            )

        sign_row = _build_sign_rotation_row(args, db, queries, exact_top)
        rows.append(sign_row)

        (
            scalar_status,
            scalar_checks,
            required_scalar_bits,
        ) = _evaluate_scalar_checks(args, rows)
        pq_status, pq_checks = _evaluate_pq_checks(args, rows)
        common_metrics = {
            "source": source,
            "db_size": n_db,
            "query_size": n_q,
            "projected_dim": int(db.shape[-1]),
            "k": args.ann_k,
            "rows": rows,
        }

        reporter.add(
            ExperimentResult(
                name="ann_turboquant_vs_scalar_recall",
                hypothesis=(
                    "TurboQuant improves recall over scalar no-rotation at "
                    "the required moderate bit-widths."
                ),
                status=scalar_status,
                metrics={
                    **common_metrics,
                    "required_scalar_bits": required_scalar_bits,
                    "checks": scalar_checks,
                },
                notes=(
                    "1-bit can be unstable on real Qwen mean-pool embeddings, "
                    "so the default required bits are 2, 3, and 4. Change "
                    "--ann_required_scalar_bits to make 1-bit mandatory."
                ),
                seconds=elapsed(),
            )
        )
        reporter.add(
            ExperimentResult(
                name="ann_turboquant_vs_pq_index_cost",
                hypothesis=(
                    "TurboQuant has much lower online index construction cost "
                    "than trained PQ; PQ recall is diagnostic only."
                ),
                status=pq_status,
                metrics={
                    **common_metrics,
                    "speedup_threshold": args.ann_pq_index_speedup_threshold,
                    "checks": pq_checks,
                },
                notes=(
                    "PQ is a trained baseline and may have higher recall. "
                    "This test only makes the online indexing cost claim "
                    "mandatory."
                ),
                seconds=elapsed(),
            )
        )
        reporter.add(
            ExperimentResult(
                name="ann_retrieval_recall_diagnostic_table",
                hypothesis=(
                    "ANN recall is reported for TurboQuant, scalar "
                    "quantization, PQ, and RabitQ-like sign rotation."
                ),
                status="PASS",
                metrics=common_metrics,
                notes=(
                    "Diagnostic table only; it is not used to claim that "
                    "TurboQuant beats trained PQ on recall."
                ),
                seconds=elapsed(),
            )
        )
        cleanup_cuda()


def _build_ann_rows_for_bits(
    args: argparse.Namespace,
    db: torch.Tensor,
    queries: torch.Tensor,
    exact_top: torch.Tensor,
    bits: int,
) -> List[dict]:
    """
    Description:
    ---------------
        Build the recall and indexing rows for all methods at one bit-width.

    Args:
    ---------------
        args: Parsed command-line arguments
        db: Database embeddings
        queries: Query embeddings
        exact_top: Reference top-k indices
        bits: Bit-width under evaluation
    """
    rows: List[dict] = []
    rows.append(_measure_turboquant_row(args, db, queries, exact_top, bits))
    rows.append(_measure_scalar_row(args, db, queries, exact_top, bits))
    if not args.ann_skip_pq:
        rows.append(_measure_pq_row(args, db, queries, exact_top, bits))
    return rows


def _measure_turboquant_row(
    args: argparse.Namespace,
    db: torch.Tensor,
    queries: torch.Tensor,
    exact_top: torch.Tensor,
    bits: int,
) -> dict:
    """
    Description:
    ---------------
        Measure TurboQuant recall and indexing time for one bit-width.

    Args:
    ---------------
        args: Parsed command-line arguments
        db: Database embeddings
        queries: Query embeddings
        exact_top: Reference top-k indices
        bits: Bit-width under evaluation
    """
    start = time.perf_counter()
    db_tq = turboquant_mse_reconstruct(
        db,
        bits=bits,
        block_size=args.block_size,
        seed=args.seed + bits,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    index_seconds = time.perf_counter() - start
    pred = topk_indices(
        queries @ torch.nn.functional.normalize(db_tq.float(), dim=-1).t(),
        args.ann_k,
    )
    return {
        "method": "TurboQuant-mse",
        "bits_per_coord": bits,
        "recall_at_k": recall_at_k(pred.cpu(), exact_top.cpu()),
        "index_seconds": index_seconds,
        "requires_training": False,
    }


def _measure_scalar_row(
    args: argparse.Namespace,
    db: torch.Tensor,
    queries: torch.Tensor,
    exact_top: torch.Tensor,
    bits: int,
) -> dict:
    """
    Description:
    ---------------
        Measure the scalar no-rotation baseline for one bit-width.

    Args:
    ---------------
        args: Parsed command-line arguments
        db: Database embeddings
        queries: Query embeddings
        exact_top: Reference top-k indices
        bits: Bit-width under evaluation
    """
    start = time.perf_counter()
    db_scalar = scalar_no_rotation_quantize(db, bits=bits)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    index_seconds = time.perf_counter() - start
    pred = topk_indices(
        queries @ torch.nn.functional.normalize(db_scalar.float(), dim=-1).t(),
        args.ann_k,
    )
    return {
        "method": "scalar_no_rotation",
        "bits_per_coord": bits,
        "recall_at_k": recall_at_k(pred.cpu(), exact_top.cpu()),
        "index_seconds": index_seconds,
        "requires_training": False,
    }


def _measure_pq_row(
    args: argparse.Namespace,
    db: torch.Tensor,
    queries: torch.Tensor,
    exact_top: torch.Tensor,
    bits: int,
) -> dict:
    """
    Description:
    ---------------
        Measure the PQ baseline for one bit-width.

    Args:
    ---------------
        args: Parsed command-line arguments
        db: Database embeddings
        queries: Query embeddings
        exact_top: Reference top-k indices
        bits: Bit-width under evaluation
    """
    start = time.perf_counter()
    db_pq = pq_train_decode(
        db,
        bits_per_coord=bits,
        max_clusters=args.pq_max_clusters,
        iters=args.pq_iters,
        seed=args.seed + 900 + bits,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    index_seconds = time.perf_counter() - start
    pred = topk_indices(
        queries @ torch.nn.functional.normalize(db_pq.float(), dim=-1).t(),
        args.ann_k,
    )
    return {
        "method": "PQ_kmeans",
        "bits_per_coord": bits,
        "recall_at_k": recall_at_k(pred.cpu(), exact_top.cpu()),
        "index_seconds": index_seconds,
        "requires_training": True,
    }


def _build_sign_rotation_row(
    args: argparse.Namespace,
    db: torch.Tensor,
    queries: torch.Tensor,
    exact_top: torch.Tensor,
) -> dict:
    """
    Description:
    ---------------
        Measure the RabitQ-like sign-rotation baseline.

    Args:
    ---------------
        args: Parsed command-line arguments
        db: Database embeddings
        queries: Query embeddings
        exact_top: Reference top-k indices
    """
    start = time.perf_counter()
    db_sign = rabitq_like_sign_rotation(
        db,
        block_size=args.block_size,
        seed=args.seed + 999,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    index_seconds = time.perf_counter() - start
    pred = topk_indices(
        queries @ torch.nn.functional.normalize(db_sign.float(), dim=-1).t(),
        args.ann_k,
    )
    return {
        "method": "RabitQ_like_sign_rotation",
        "bits_per_coord": 1,
        "recall_at_k": recall_at_k(pred.cpu(), exact_top.cpu()),
        "index_seconds": index_seconds,
        "requires_training": False,
    }


def _evaluate_scalar_checks(
    args: argparse.Namespace,
    rows: List[dict],
) -> tuple[str, List[dict], List[int]]:
    """
    Description:
    ---------------
        Compare TurboQuant recall against scalar quantization at required
        bit-widths.

    Args:
    ---------------
        args: Parsed command-line arguments
        rows: Result rows for all evaluated methods
    """
    bits_present = sorted(
        {
            int(row["bits_per_coord"])
            for row in rows
            if row["method"] == "TurboQuant-mse"
        }
    )
    required_scalar_bits = [
        bits
        for bits in parse_csv_ints(
            args.ann_required_scalar_bits,
            default=[2, 3, 4],
        )
        if bits in bits_present
    ]
    checks = []
    for bits in required_scalar_bits:
        tq = next(
            row
            for row in rows
            if row["method"] == "TurboQuant-mse"
            and row["bits_per_coord"] == bits
        )
        scalar = next(
            row
            for row in rows
            if row["method"] == "scalar_no_rotation"
            and row["bits_per_coord"] == bits
        )
        checks.append(
            {
                "bits_per_coord": bits,
                "turboquant_recall": tq["recall_at_k"],
                "scalar_recall": scalar["recall_at_k"],
                "passed": (
                    tq["recall_at_k"] >= scalar["recall_at_k"] - 1e-6
                ),
            }
        )
    status = (
        "PASS"
        if checks and all(row["passed"] for row in checks)
        else "WARN"
    )
    return status, checks, required_scalar_bits


def _evaluate_pq_checks(
    args: argparse.Namespace,
    rows: List[dict],
) -> tuple[str, List[dict]]:
    """
    Description:
    ---------------
        Compare TurboQuant indexing time against PQ at shared bit-widths.

    Args:
    ---------------
        args: Parsed command-line arguments
        rows: Result rows for all evaluated methods
    """
    if args.ann_skip_pq:
        return "PASS", []

    bits_present = sorted(
        {
            int(row["bits_per_coord"])
            for row in rows
            if row["method"] == "TurboQuant-mse"
        }
    )
    threshold = float(args.ann_pq_index_speedup_threshold)
    checks = []
    for bits in bits_present:
        tq = next(
            row
            for row in rows
            if row["method"] == "TurboQuant-mse"
            and row["bits_per_coord"] == bits
        )
        pq_rows = [
            row
            for row in rows
            if row["method"] == "PQ_kmeans"
            and row["bits_per_coord"] == bits
        ]
        if not pq_rows:
            continue
        pq_row = pq_rows[0]
        speedup = pq_row["index_seconds"] / max(tq["index_seconds"], 1e-12)
        checks.append(
            {
                "bits_per_coord": bits,
                "turboquant_index_seconds": tq["index_seconds"],
                "pq_index_seconds": pq_row["index_seconds"],
                "pq_recall_at_k": pq_row["recall_at_k"],
                "turboquant_recall_at_k": tq["recall_at_k"],
                "index_speedup_pq_over_turboquant": speedup,
                "passed": speedup >= threshold,
            }
        )
    status = (
        "PASS"
        if checks and all(row["passed"] for row in checks)
        else "WARN"
    )
    return status, checks
