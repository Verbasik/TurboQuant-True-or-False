from __future__ import annotations

# Standard library imports
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Union

# Local application imports
from turboquant.domain.models import ExperimentResult


def compact_metrics(metrics: Dict[str, Any], max_items: int = 6) -> str:
    """
    Description:
    ---------------
        Convert a metrics dictionary into a compact one-line summary.

    Args:
    ---------------
        metrics: Metrics to render
        max_items: Maximum number of metric entries to include
    """
    parts: List[str] = []
    for index, (key, value) in enumerate(metrics.items()):
        if index >= max_items:
            parts.append("...")
            break
        if isinstance(value, float):
            parts.append(f"{key}={value:.5g}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


class Reporter:
    """
    Description:
    ---------------
        Collect experiment results and persist them in JSONL, CSV, and
        Markdown formats.

    Args:
    ---------------
        out_dir: Output directory for generated artifacts
    """

    def __init__(self, out_dir: Union[str, Path]) -> None:
        """
        Description:
        ---------------
            Initialize the reporter state and prepare output file paths.

        Args:
        ---------------
            out_dir: Output directory for generated artifacts
        """
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.results: List[ExperimentResult] = []
        self.jsonl_path = self.out_dir / "results.jsonl"
        if self.jsonl_path.exists():
            self.jsonl_path.unlink()

    def add(self, result: ExperimentResult) -> None:
        """
        Description:
        ---------------
            Append one result to the in-memory collection and persist it to the
            incremental JSONL report.

        Args:
        ---------------
            result: Experiment result to record
        """
        self.results.append(result)
        with self.jsonl_path.open("a", encoding="utf-8") as file_handle:
            payload = json.dumps(
                asdict(result),
                ensure_ascii=False,
                default=str,
            )
            file_handle.write(payload + "\n")
        print(
            f"[{result.status:>6}] {result.name}: "
            f"{compact_metrics(result.metrics)}"
        )
        if result.notes:
            print(f"        {result.notes}")

    def save(self, args: argparse.Namespace) -> None:
        """
        Description:
        ---------------
            Persist collected results and execution arguments to disk.

        Args:
        ---------------
            args: Parsed command-line arguments for the run
        """
        summary_path = self.out_dir / "summary.md"
        csv_path = self.out_dir / "results.csv"
        args_path = self.out_dir / "args.json"

        with args_path.open("w", encoding="utf-8") as file_handle:
            json.dump(
                vars(args),
                file_handle,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

        with csv_path.open("w", encoding="utf-8", newline="") as file_handle:
            writer = csv.writer(file_handle)
            writer.writerow(
                [
                    "name",
                    "hypothesis",
                    "status",
                    "seconds",
                    "metrics",
                    "notes",
                ]
            )
            for result in self.results:
                metrics_text = json.dumps(
                    result.metrics,
                    ensure_ascii=False,
                    default=str,
                )
                writer.writerow(
                    [
                        result.name,
                        result.hypothesis,
                        result.status,
                        f"{result.seconds:.3f}",
                        metrics_text,
                        result.notes,
                    ]
                )

        pass_count = sum(
            1 for result in self.results if result.status == "PASS"
        )
        warn_count = sum(
            1 for result in self.results if result.status == "WARN"
        )
        fail_count = sum(
            1 for result in self.results if result.status == "FAIL"
        )
        skip_count = sum(
            1 for result in self.results if result.status == "SKIP"
        )

        lines: List[str] = []
        lines.append("# TurboQuant / Qwen3.6-27B experiment report\n")
        lines.append(f"Output directory: `{self.out_dir}`\n")
        lines.append(
            f"Summary: PASS={pass_count}, WARN={warn_count}, "
            f"FAIL={fail_count}, SKIP={skip_count}\n"
        )
        lines.append("## Results\n")
        for result in self.results:
            lines.append(f"### {result.status}: {result.name}\n")
            lines.append(f"**Hypothesis:** {result.hypothesis}\n")
            lines.append(f"**Runtime:** {result.seconds:.2f} s\n")
            if result.notes:
                lines.append(f"**Notes:** {result.notes}\n")
            metrics_block = json.dumps(
                result.metrics,
                indent=2,
                ensure_ascii=False,
                default=str,
            )
            lines.append(f"```json\n{metrics_block}\n```\n")

        summary_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"\nReport written to: {summary_path}")
        print(f"JSONL written to:  {self.jsonl_path}")
        print(f"CSV written to:    {csv_path}")
