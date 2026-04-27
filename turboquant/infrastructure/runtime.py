from __future__ import annotations

# Standard library imports
import contextlib
import gc
import importlib.util
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence
from typing import Union

# Third-party imports
import numpy as np
import torch


@contextlib.contextmanager
def timed() -> Iterable[Callable[[], float]]:
    """
    Description:
    ---------------
        Measure elapsed wall-clock time for a code block.

    Args:
    ---------------
        None.
    """
    start = time.perf_counter()
    yield lambda: time.perf_counter() - start


def set_seed(seed: int) -> None:
    """
    Description:
    ---------------
        Seed Python, NumPy, and PyTorch random generators.

    Args:
    ---------------
        seed: Shared deterministic seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """
    Description:
    ---------------
        Return the preferred execution device.

    Args:
    ---------------
        prefer_cuda: Whether CUDA should be preferred over CPU
    """
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def cleanup_cuda() -> None:
    """
    Description:
    ---------------
        Release cached CUDA memory after heavy operations.

    Args:
    ---------------
        None.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def as_float(x: Any, default: float = float("nan")) -> float:
    """
    Description:
    ---------------
        Convert a value to float with a fallback default.

    Args:
    ---------------
        x: Value to convert
        default: Fallback value for conversion failures
    """
    try:
        return float(x)
    except Exception:
        return default


def parse_csv_floats(
    value: Union[str, Sequence[float], None],
    default: Optional[Sequence[float]] = None,
) -> List[float]:
    """
    Description:
    ---------------
        Parse comma-separated float values into a list.

    Args:
    ---------------
        value: Raw value or sequence to normalize
        default: Default sequence when the value is empty
    """
    if value is None:
        return list(default or [])
    if isinstance(value, str):
        if not value.strip():
            return list(default or [])
        return [
            float(item.strip())
            for item in value.split(",")
            if item.strip()
        ]
    return [float(item) for item in value]


def parse_csv_ints(
    value: Union[str, Sequence[int], None],
    default: Optional[Sequence[int]] = None,
) -> List[int]:
    """
    Description:
    ---------------
        Parse comma-separated integer values into a list.

    Args:
    ---------------
        value: Raw value or sequence to normalize
        default: Default sequence when the value is empty
    """
    if value is None:
        return list(default or [])
    if isinstance(value, str):
        if not value.strip():
            return list(default or [])
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    return [int(item) for item in value]


def mean_bool(xs: Sequence[bool]) -> float:
    """
    Description:
    ---------------
        Compute the mean of boolean values as a float.

    Args:
    ---------------
        xs: Boolean values to average
    """
    return (
        float(np.mean([1.0 if value else 0.0 for value in xs]))
        if xs
        else 0.0
    )


def read_json_or_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Description:
    ---------------
        Load JSON or JSONL data into a list of dictionaries.

    Args:
    ---------------
        path: File path to read
    """
    file_path = Path(path)
    if not file_path.exists():
        return []

    if file_path.suffix.lower() == ".jsonl":
        rows: List[Dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as file_handle:
            for line in file_handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    if file_path.suffix.lower() == ".json":
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict)]
        if isinstance(data, dict):
            for key in ("data", "rows", "examples", "test", "validation"):
                if isinstance(data.get(key), list):
                    return [row for row in data[key] if isinstance(row, dict)]
            return [data]
    return []


def torch_dtype_from_string(name: str) -> torch.dtype:
    """
    Description:
    ---------------
        Map a CLI dtype string to its PyTorch dtype equivalent.

    Args:
    ---------------
        name: Dtype name from the CLI
    """
    name = name.lower()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"fp32", "float32", "float"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def cuda_info() -> Dict[str, Any]:
    """
    Description:
    ---------------
        Collect a lightweight summary of the active CUDA device.

    Args:
    ---------------
        None.
    """
    if not torch.cuda.is_available():
        return {"cuda": False}

    properties = torch.cuda.get_device_properties(0)
    return {
        "cuda": True,
        "device_name": properties.name,
        "total_memory_gib": properties.total_memory / (1024**3),
        "capability": f"{properties.major}.{properties.minor}",
        "torch_version": torch.__version__,
    }


def flash_attn_2_is_available() -> bool:
    """
    Description:
    ---------------
        Detect whether FlashAttention 2 can be requested safely.

    Args:
    ---------------
        None.
    """
    try:
        from transformers.utils import (  # type: ignore
            is_flash_attn_2_available,
        )

        return bool(is_flash_attn_2_available())
    except Exception:
        return importlib.util.find_spec("flash_attn") is not None


def attention_implementation_candidates(args: Any) -> List[Optional[str]]:
    """
    Description:
    ---------------
        Resolve the ordered list of attention backends to try.

    Args:
    ---------------
        args: Parsed command-line arguments
    """
    requested = str(
        getattr(args, "attn_implementation", "auto") or "auto"
    ).lower()
    strict = bool(getattr(args, "strict_attention_implementation", False))
    valid = {
        "auto",
        "eager",
        "sdpa",
        "flash_attention_2",
        "flash_attention_3",
        "flex_attention",
    }
    if requested not in valid:
        raise ValueError(
            f"Unsupported --attn_implementation={requested!r}; "
            f"expected one of {sorted(valid)}"
        )

    if requested == "auto":
        return [None] if strict else [None, "sdpa", "eager"]

    if requested == "flash_attention_2" and not flash_attn_2_is_available():
        message = (
            "Requested --attn_implementation flash_attention_2, but "
            "flash-attn is not importable or available in this environment."
        )
        if strict:
            raise ImportError(
                message
                + " Install a compatible flash-attn build or remove "
                + "--strict_attention_implementation."
            )
        print(message + " Falling back to sdpa, then eager.")
        return ["sdpa", "eager"]

    if strict:
        return [requested]

    fallbacks: List[Optional[str]] = [requested]
    for backend in ("sdpa", "eager"):
        if backend != requested:
            fallbacks.append(backend)
    return fallbacks


def model_attention_name(model: Any) -> str:
    """
    Description:
    ---------------
        Inspect a loaded model and return the resolved attention backend name.

    Args:
    ---------------
        model: Loaded model instance
    """
    candidates = (
        getattr(model, "config", None),
        getattr(getattr(model, "config", None), "text_config", None),
    )
    for candidate in candidates:
        if candidate is None:
            continue
        for attribute in (
            "_attn_implementation",
            "_attn_implementation_internal",
            "attn_implementation",
        ):
            value = getattr(candidate, attribute, None)
            if value:
                return str(value)
    return "unknown"


def configure_runtime(
    args: Any,
    is_power_of_two: Callable[[int], bool],
) -> None:
    """
    Description:
    ---------------
        Configure deterministic execution and validate critical runtime flags.

    Args:
    ---------------
        args: Parsed command-line arguments
        is_power_of_two: Validation callback for block sizes
    """
    set_seed(args.seed)
    if args.cpu:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if torch.cuda.is_available() and not args.cpu:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    if not is_power_of_two(args.block_size):
        raise ValueError("--block_size must be a power of two")
    if args.no_load_model:
        args.load_model = False
