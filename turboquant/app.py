from __future__ import annotations

# Local application imports
from turboquant.application.runner import run
from turboquant.cli import parse_args
from turboquant.domain.quantization import is_power_of_two
from turboquant.infrastructure.runtime import configure_runtime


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
    configure_runtime(args, is_power_of_two=is_power_of_two)
    run(args)
