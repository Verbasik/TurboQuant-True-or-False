from __future__ import annotations

# Standard library imports
import argparse
import math
import random
import warnings
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

# Local application imports
from turboquant.infrastructure.runtime import read_json_or_jsonl


def normalize_longbench_item(
    cfg: str,
    item: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Description:
    ---------------
        Normalize one LongBench item to the fields expected by the local
        evaluation harness.

    Args:
    ---------------
        cfg: LongBench configuration name
        item: Raw dataset row
    """
    out = dict(item)
    out.setdefault("config", cfg)
    if "context" not in out:
        for key in ("article", "document", "passage", "text"):
            if key in out:
                out["context"] = out[key]
                break
    if "input" not in out:
        for key in ("question", "query", "instruction"):
            if key in out:
                out["input"] = out[key]
                break
    if "answers" not in out and "answer" in out:
        out["answers"] = out["answer"]
    return out


def sample_longbench_rows(
    rows: Sequence[Dict[str, Any]],
    cfg: str,
    n: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """
    Description:
    ---------------
        Randomly sample and normalize LongBench rows for one configuration.

    Args:
    ---------------
        rows: Candidate dataset rows
        cfg: LongBench configuration name
        n: Number of rows to sample
        rng: Random generator used for sampling
    """
    if not rows or n <= 0:
        return []
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    return [
        normalize_longbench_item(cfg, rows[index])
        for index in indices[:n]
    ]


def read_longbench_table(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Description:
    ---------------
        Read a LongBench file in JSON, JSONL, or parquet format.

    Args:
    ---------------
        path: File path to read
    """
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".json", ".jsonl"}:
        return read_json_or_jsonl(file_path)
    if suffix == ".parquet":
        try:
            import pandas as pd  # type: ignore

            records = pd.read_parquet(file_path).to_dict("records")
            return [dict(row) for row in records]
        except Exception:
            try:
                from datasets import Dataset  # type: ignore

                dataset = Dataset.from_parquet(str(file_path))
                return [dict(row) for row in dataset]
            except Exception as exc:
                warnings.warn(
                    f"Could not read parquet LongBench file {file_path}: {exc}"
                )
    return []


def find_longbench_files(base: Union[str, Path], cfg: str) -> List[Path]:
    """
    Description:
    ---------------
        Search a directory for files that match a LongBench configuration.

    Args:
    ---------------
        base: Base directory to search
        cfg: LongBench configuration name
    """
    root = Path(base)
    if not root.exists():
        return []

    candidates: List[Path] = []
    names = [cfg, f"{cfg}_e", f"{cfg}-e", f"{cfg}.test", f"{cfg}_test"]
    for name in names:
        for suffix in (".jsonl", ".json", ".parquet"):
            candidates.extend(
                [
                    root / f"{name}{suffix}",
                    root / "data" / f"{name}{suffix}",
                    root / cfg / f"test{suffix}",
                    root / cfg / f"validation{suffix}",
                ]
            )

    seen: set[Path] = set()
    existing: List[Path] = []
    for candidate in candidates:
        if candidate.exists() and candidate not in seen:
            existing.append(candidate)
            seen.add(candidate)
    if existing:
        return existing

    for pattern in ("*.jsonl", "*.json", "*.parquet"):
        for path in root.rglob(pattern):
            if cfg.lower() in path.name.lower():
                existing.append(path)
    return existing


def load_longbench_from_local_dir(
    local_dir: Union[str, Path],
    configs: Sequence[str],
    max_examples: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Description:
    ---------------
        Load LongBench examples from an existing local directory tree.

    Args:
    ---------------
        local_dir: Base directory with LongBench files
        configs: Requested LongBench configurations
        max_examples: Maximum number of examples to return
        seed: Random seed for sampling
    """
    rng = random.Random(seed)
    examples: List[Dict[str, Any]] = []
    errors: List[str] = []
    per_cfg = max(1, math.ceil(max_examples / max(1, len(configs))))
    for cfg in configs:
        files = find_longbench_files(local_dir, cfg)
        if not files:
            errors.append(f"local: no files for {cfg} under {local_dir}")
            continue
        cfg_rows: List[Dict[str, Any]] = []
        for file_path in files:
            rows = read_longbench_table(file_path)
            if rows:
                cfg_rows.extend(rows)
        if not cfg_rows:
            errors.append(
                f"local: files found for {cfg}, but no rows could be parsed"
            )
            continue
        examples.extend(sample_longbench_rows(cfg_rows, cfg, per_cfg, rng))
        if len(examples) >= max_examples:
            return examples[:max_examples], errors
    return examples[:max_examples], errors


def download_longbench_file(
    url: str,
    dst: Path,
    timeout_s: int = 60,
) -> bool:
    """
    Description:
    ---------------
        Download a LongBench file to the local cache directory.

    Args:
    ---------------
        url: Remote file URL
        dst: Local destination path
        timeout_s: Network timeout in seconds
    """
    try:
        import urllib.request

        dst.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "turboquant-longbench-loader"},
        )
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            if getattr(response, "status", 200) >= 400:
                return False
            dst.write_bytes(response.read())
        return dst.exists() and dst.stat().st_size > 0
    except Exception:
        return False


def load_longbench_from_candidate_urls(
    download_dir: Union[str, Path],
    configs: Sequence[str],
    max_examples: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Description:
    ---------------
        Try a fixed list of candidate LongBench URLs and then load the
        downloaded files locally.

    Args:
    ---------------
        download_dir: Cache directory for downloaded files
        configs: Requested LongBench configurations
        max_examples: Maximum number of examples to return
        seed: Random seed for sampling
    """
    base = Path(download_dir)
    errors: List[str] = []
    url_templates = [
        (
            "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/"
            "data/{cfg}.jsonl"
        ),
        (
            "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/"
            "{cfg}.jsonl"
        ),
        (
            "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/"
            "data/{cfg}_e.jsonl"
        ),
        (
            "https://raw.githubusercontent.com/THUDM/LongBench/main/data/"
            "{cfg}.jsonl"
        ),
        (
            "https://raw.githubusercontent.com/THUDM/LongBench/main/data/"
            "{cfg}_e.jsonl"
        ),
        (
            "https://raw.githubusercontent.com/THUDM/LongBench/main/dataset/"
            "{cfg}.jsonl"
        ),
    ]
    for cfg in configs:
        if find_longbench_files(base, cfg):
            continue
        downloaded = False
        for template in url_templates:
            url = template.format(cfg=cfg)
            suffix = Path(url.split("?")[0]).suffix or ".jsonl"
            dst = base / f"{cfg}{suffix}"
            if download_longbench_file(url, dst):
                downloaded = True
                break
        if not downloaded:
            errors.append(
                f"remote-url: could not download {cfg} from candidate "
                "LongBench URLs"
            )
    examples, local_errors = load_longbench_from_local_dir(
        base,
        configs,
        max_examples,
        seed,
    )
    return examples, errors + local_errors


def load_longbench_from_hf_snapshot(
    repo_id: str,
    download_dir: Union[str, Path],
    configs: Sequence[str],
    max_examples: int,
    seed: int,
    local_files_only: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Description:
    ---------------
        Load LongBench files from a Hugging Face dataset snapshot.

    Args:
    ---------------
        repo_id: Hugging Face dataset repository id
        download_dir: Local snapshot directory
        configs: Requested LongBench configurations
        max_examples: Maximum number of examples to return
        seed: Random seed for sampling
        local_files_only: Whether network downloads are forbidden
    """
    try:
        from huggingface_hub import snapshot_download  # type: ignore

        local_path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(download_dir),
            local_files_only=local_files_only,
            allow_patterns=[
                "*.json",
                "*.jsonl",
                "*.parquet",
                "data/*",
                "**/*.json",
                "**/*.jsonl",
                "**/*.parquet",
            ],
        )
    except Exception as exc:
        return [], [f"hf_snapshot: {exc}"]
    return load_longbench_from_local_dir(
        local_path,
        configs,
        max_examples,
        seed,
    )


def load_longbench_from_datasets(
    configs: Sequence[str],
    max_examples: int,
    seed: int,
    local_files_only: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Description:
    ---------------
        Load LongBench examples using the datasets library.

    Args:
    ---------------
        configs: Requested LongBench configurations
        max_examples: Maximum number of examples to return
        seed: Random seed for sampling
        local_files_only: Included for interface parity with other loaders
    """
    del local_files_only
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:
        return [], [f"datasets import failed: {exc}"]

    examples: List[Dict[str, Any]] = []
    errors: List[str] = []
    rng = random.Random(seed)
    per_cfg = max(1, math.ceil(max_examples / max(1, len(configs))))
    for cfg in configs:
        loaded = None
        for split in ("test", "validation", "train"):
            try:
                loaded = load_dataset(
                    "THUDM/LongBench",
                    cfg,
                    split=split,
                    trust_remote_code=True,
                    download_mode="reuse_dataset_if_exists",
                    verification_mode="no_checks",
                )
                break
            except TypeError:
                try:
                    loaded = load_dataset("THUDM/LongBench", cfg, split=split)
                    break
                except Exception as exc:
                    errors.append(f"datasets:{cfg}:{split}: {exc}")
            except Exception as exc:
                errors.append(f"datasets:{cfg}:{split}: {exc}")
        if loaded is None:
            continue
        rows = [dict(loaded[index]) for index in range(len(loaded))]
        examples.extend(sample_longbench_rows(rows, cfg, per_cfg, rng))
        if len(examples) >= max_examples:
            return examples[:max_examples], errors
    return examples[:max_examples], errors


def load_longbench_examples(
    args: Union[argparse.Namespace, Any],
    configs: Sequence[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Description:
    ---------------
        Resolve LongBench examples using the configured local and remote
        fallback chain.

    Args:
    ---------------
        args: Parsed command-line arguments
        configs: Requested LongBench configurations
    """
    max_examples = int(args.longbench_max_examples)
    seed = int(args.seed + 707)
    errors: List[str] = []
    tried: List[str] = []

    if getattr(args, "longbench_local_dir", ""):
        tried.append("local_dir")
        examples, loader_errors = load_longbench_from_local_dir(
            args.longbench_local_dir,
            configs,
            max_examples,
            seed,
        )
        errors.extend(loader_errors)
        if examples:
            return examples, {
                "source": "local_dir",
                "errors": errors,
                "configs": list(configs),
            }

    cache_dir = Path(
        getattr(args, "longbench_download_dir", "")
        or Path(args.out_dir) / "longbench_data"
    )
    if cache_dir.exists():
        tried.append("download_dir_existing")
        examples, loader_errors = load_longbench_from_local_dir(
            cache_dir,
            configs,
            max_examples,
            seed,
        )
        errors.extend(loader_errors)
        if examples:
            return examples, {
                "source": "download_dir_existing",
                "errors": errors,
                "configs": list(configs),
            }

    tried.append("datasets")
    examples, loader_errors = load_longbench_from_datasets(
        configs,
        max_examples,
        seed,
        local_files_only=bool(
            getattr(args, "datasets_local_files_only", False)
        ),
    )
    errors.extend(loader_errors[-10:])
    if examples:
        return examples, {
            "source": "datasets",
            "errors": errors,
            "configs": list(configs),
        }

    if not bool(getattr(args, "datasets_local_files_only", False)):
        tried.append("hf_snapshot")
        examples, loader_errors = load_longbench_from_hf_snapshot(
            getattr(args, "longbench_hf_repo", "THUDM/LongBench"),
            cache_dir,
            configs,
            max_examples,
            seed,
            local_files_only=False,
        )
        errors.extend(loader_errors[-10:])
        if examples:
            return examples, {
                "source": "hf_snapshot",
                "errors": errors,
                "configs": list(configs),
            }

    if (
        bool(getattr(args, "longbench_allow_remote_download", True))
        and not bool(getattr(args, "datasets_local_files_only", False))
    ):
        tried.append("candidate_urls")
        examples, loader_errors = load_longbench_from_candidate_urls(
            cache_dir,
            configs,
            max_examples,
            seed,
        )
        errors.extend(loader_errors[-10:])
        if examples:
            return examples, {
                "source": "candidate_urls",
                "errors": errors,
                "configs": list(configs),
            }

    return [], {
        "source": "none",
        "tried": tried,
        "errors": errors[-30:],
        "configs": list(configs),
    }


def longbench_prompt(item: Dict[str, Any]) -> Tuple[str, List[str]]:
    """
    Description:
    ---------------
        Build the simplified LongBench prompt and normalize the answer list.

    Args:
    ---------------
        item: Normalized LongBench example
    """
    context = str(item.get("context", ""))
    question = str(item.get("input", item.get("question", "")))
    answers = item.get("answers", item.get("answer", []))
    if isinstance(answers, str):
        answers = [answers]
    if not isinstance(answers, list):
        answers = [str(answers)]
    prompt = (
        "Read the following long context and answer the question. "
        "Use the shortest answer that is supported by the context.\n\n"
        f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
    )
    return prompt, [str(answer) for answer in answers]


def answer_contains(pred: str, answers: Sequence[str]) -> bool:
    """
    Description:
    ---------------
        Check whether any normalized answer string appears in the prediction.

    Args:
    ---------------
        pred: Model prediction
        answers: Reference answers
    """
    prediction = pred.lower().strip()
    for answer in answers:
        normalized = str(answer).lower().strip()
        if normalized and normalized in prediction:
            return True
    return False
