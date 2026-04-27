from __future__ import annotations

# Local application imports
from turboquant.application.runner import run
from turboquant.cli import parse_args
from turboquant.domain.quantization import is_power_of_two
from turboquant.infrastructure.runtime import configure_runtime

LEGACY_FULL_RUN_OUT_DIR = "runs/tq_qwen36_27b_full_sdpa_v3"
CANONICAL_FULL_RUN_OUT_DIR = "runs/tq_qwen36_27b_full_sdpa"


def normalize_out_dir(out_dir: str) -> str:
    """
    Description:
    ---------------
        Normalize legacy output directory names to the canonical project
        naming scheme.

    Args:
    ---------------
        out_dir: Raw output directory from the command line
    """
    if out_dir == LEGACY_FULL_RUN_OUT_DIR:
        return CANONICAL_FULL_RUN_OUT_DIR
    return out_dir


def main() -> None:
    """
    Description:
    ---------------
        Parse command-line arguments, configure the runtime environment,
        and run the selected TurboQuant workflow.

    Args:
    ---------------
        None.
    """
    args = parse_args()
    args.out_dir = normalize_out_dir(args.out_dir)
    configure_runtime(args, is_power_of_two=is_power_of_two)
    run(args)
