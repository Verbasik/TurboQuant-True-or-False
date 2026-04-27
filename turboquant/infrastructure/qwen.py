from __future__ import annotations

# Standard library imports
import argparse
import copy
import warnings
from typing import Any, List, Optional, Tuple

# Third-party imports
import torch
from tqdm.auto import tqdm

# Local application imports
from turboquant.domain.models import QwenKVConfig
from turboquant.domain.quantization import turboquant_mse_reconstruct
from turboquant.infrastructure.runtime import (
    attention_implementation_candidates,
    cleanup_cuda,
    model_attention_name,
    torch_dtype_from_string,
)


def get_qwen_kv_config(
    model_id: str,
    dtype_bytes: int = 2,
) -> QwenKVConfig:
    """
    Description:
    ---------------
        Load the Qwen configuration needed for KV-cache accounting, falling
        back to known defaults when the remote config is unavailable.

    Args:
    ---------------
        model_id: Hugging Face model identifier
        dtype_bytes: Bytes consumed by one scalar value
    """
    cfg = QwenKVConfig(model_id=model_id, dtype_bytes=dtype_bytes)
    try:
        from transformers import AutoConfig

        hf_cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
        layer_types = getattr(text_cfg, "layer_types", None)
        if layer_types:
            cfg.full_attention_layers = sum(
                1 for value in layer_types if str(value) == "full_attention"
            )
        cfg.hidden_size = int(
            getattr(text_cfg, "hidden_size", cfg.hidden_size)
        )
        cfg.num_hidden_layers = int(
            getattr(text_cfg, "num_hidden_layers", cfg.num_hidden_layers)
        )
        cfg.num_key_value_heads = int(
            getattr(text_cfg, "num_key_value_heads", cfg.num_key_value_heads)
        )
        cfg.head_dim = int(getattr(text_cfg, "head_dim", cfg.head_dim))
        cfg.max_position_embeddings = int(
            getattr(
                text_cfg,
                "max_position_embeddings",
                cfg.max_position_embeddings,
            )
        )
    except Exception as exc:
        warnings.warn(
            f"Could not load AutoConfig for {model_id}; using known "
            f"Qwen3.6-27B defaults. Error: {exc}"
        )
    return cfg


def load_qwen_model_and_tokenizer(
    args: argparse.Namespace,
) -> Tuple[Optional[Any], Optional[Any]]:
    """
    Description:
    ---------------
        Load the requested Qwen model and tokenizer using the configured
        attention fallback strategy.

    Args:
    ---------------
        args: Parsed command-line arguments
    """
    if not args.load_model:
        return None, None

    from transformers import AutoConfig, AutoTokenizer

    dtype = torch_dtype_from_string(args.torch_dtype)
    hub_kwargs = {"trust_remote_code": True}
    if bool(getattr(args, "local_files_only", False)):
        hub_kwargs["local_files_only"] = True

    print(f"Loading tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        use_fast=True,
        **hub_kwargs,
    )
    print(f"Loading model: {args.model_id} as {dtype}")

    base_config = AutoConfig.from_pretrained(args.model_id, **hub_kwargs)
    if hasattr(base_config, "language_model_only"):
        base_config.language_model_only = True

    try:
        candidates = attention_implementation_candidates(args)
    except Exception as exc:
        raise RuntimeError(
            "Could not prepare attention implementation candidates: "
            f"{exc}"
        ) from exc

    errors: List[str] = []
    model_classes: List[Tuple[str, Any]] = []
    try:
        from transformers import AutoModelForCausalLM

        model_classes.append(("AutoModelForCausalLM", AutoModelForCausalLM))
    except Exception as exc:
        errors.append(f"AutoModelForCausalLM import: {exc}")
    try:
        from transformers import AutoModelForImageTextToText

        model_classes.append(
            ("AutoModelForImageTextToText", AutoModelForImageTextToText)
        )
    except Exception as exc:
        errors.append(f"AutoModelForImageTextToText import: {exc}")

    if not model_classes:
        raise RuntimeError(
            "Could not import any compatible Transformers model class. "
            "Errors:\n" + "\n".join(errors)
        )

    for attn_impl in candidates:
        for class_name, model_cls in model_classes:
            model = _try_load_model_class(
                args,
                tokenizer,
                base_config,
                dtype,
                attn_impl,
                class_name,
                model_cls,
                errors,
            )
            if model is not None:
                return model, tokenizer

    raise RuntimeError(
        "Could not load Qwen model. Errors:\n" + "\n".join(errors)
    )


def _try_load_model_class(
    args: argparse.Namespace,
    tokenizer: Any,
    base_config: Any,
    dtype: torch.dtype,
    attn_impl: Optional[str],
    class_name: str,
    model_cls: Any,
    errors: List[str],
) -> Optional[Any]:
    """
    Description:
    ---------------
        Attempt to load one model class with one attention backend.

    Args:
    ---------------
        args: Parsed command-line arguments
        tokenizer: Already loaded tokenizer
        base_config: Base model configuration
        dtype: Torch dtype for model weights
        attn_impl: Requested attention backend
        class_name: Display name of the model class
        model_cls: Model class object
        errors: Mutable list for load errors
    """
    del tokenizer
    config = copy.deepcopy(base_config)
    if hasattr(config, "language_model_only"):
        config.language_model_only = True

    load_kwargs = dict(
        config=config,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=(
            {"": 0}
            if torch.cuda.is_available() and not args.cpu
            else None
        ),
        low_cpu_mem_usage=True,
    )
    if bool(getattr(args, "local_files_only", False)):
        load_kwargs["local_files_only"] = True
    if attn_impl is not None:
        load_kwargs["attn_implementation"] = attn_impl

    label = attn_impl if attn_impl is not None else "transformers_default"
    try:
        print(f"Trying {class_name} with attn_implementation={label}")
        model = model_cls.from_pretrained(args.model_id, **load_kwargs)
        setattr(
            args,
            "resolved_attn_implementation",
            model_attention_name(model),
        )
        setattr(args, "resolved_model_class", class_name)
        print(
            f"Loaded {class_name}; requested_attn={label}; "
            "resolved_attn="
            f"{getattr(args, 'resolved_attn_implementation', 'unknown')}"
        )
        model.eval()
        if torch.cuda.is_available() and not args.cpu:
            torch.cuda.synchronize()
        return model
    except Exception as exc:
        errors.append(f"{class_name} attn={label}: {exc}")
        cleanup_cuda()
        return None


def model_device(model: Any) -> torch.device:
    """
    Description:
    ---------------
        Return the primary device used by a loaded model.

    Args:
    ---------------
        model: Loaded model object
    """
    try:
        return next(model.parameters()).device
    except Exception:
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")


def extract_kv_like_tensors(
    obj: Any,
    head_dim: int = 256,
    max_tensors: int = 128,
) -> List[torch.Tensor]:
    """
    Description:
    ---------------
        Traverse a cache-like object and collect KV tensors with the expected
        head dimension.

    Args:
    ---------------
        obj: Cache-like object to inspect
        head_dim: Expected head dimension
        max_tensors: Maximum number of tensors to collect
    """
    tensors: List[torch.Tensor] = []
    seen_ids: set[int] = set()

    def visit(node: Any, depth: int = 0) -> None:
        """
        Description:
        ---------------
            Recursively traverse nested cache containers and collect matching
            tensors.

        Args:
        ---------------
            node: Current object being traversed
            depth: Current recursion depth
        """
        if len(tensors) >= max_tensors or depth > 8:
            return
        if torch.is_tensor(node):
            if id(node) in seen_ids:
                return
            seen_ids.add(id(node))
            if (
                node.is_floating_point()
                and node.ndim >= 3
                and int(node.shape[-1]) == int(head_dim)
            ):
                tensors.append(node)
            return
        if isinstance(node, dict):
            for value in node.values():
                visit(value, depth + 1)
            return
        if isinstance(node, (list, tuple)):
            for value in node:
                visit(value, depth + 1)
            return
        for attribute in (
            "key_cache",
            "value_cache",
            "keys",
            "values",
            "layers",
            "cache",
            "self_attention_cache",
        ):
            if hasattr(node, attribute):
                try:
                    visit(getattr(node, attribute), depth + 1)
                except Exception:
                    pass

    visit(obj)
    return tensors


def map_quantize_cache(
    obj: Any,
    bits: float,
    block_size: int,
    seed: int,
    head_dim: int = 256,
) -> Tuple[Any, int]:
    """
    Description:
    ---------------
        Recursively quantize cache tensors while preserving the surrounding
        cache container structure.

    Args:
    ---------------
        obj: Cache-like object to quantize
        bits: Effective bit-width
        block_size: Hadamard block size
        seed: Random seed for quantization
        head_dim: Expected head dimension
    """
    count = 0
    seen_ids: set[int] = set()

    def q_tensor(tensor: torch.Tensor) -> torch.Tensor:
        """
        Description:
        ---------------
            Quantize one cache tensor when it matches the expected KV shape.

        Args:
        ---------------
            tensor: Tensor to quantize
        """
        nonlocal count
        if (
            tensor.is_floating_point()
            and tensor.ndim >= 3
            and int(tensor.shape[-1]) == int(head_dim)
        ):
            count += 1
            return turboquant_mse_reconstruct(
                tensor,
                bits=bits,
                block_size=block_size,
                seed=seed + count,
            ).to(dtype=tensor.dtype)
        return tensor

    def visit(node: Any, depth: int = 0) -> Any:
        """
        Description:
        ---------------
            Recursively walk a cache object and replace quantizable tensors.

        Args:
        ---------------
            node: Current object being traversed
            depth: Current recursion depth
        """
        if depth > 8:
            return node
        if torch.is_tensor(node):
            return q_tensor(node)
        if isinstance(node, tuple):
            return tuple(visit(value, depth + 1) for value in node)
        if isinstance(node, list):
            return [visit(value, depth + 1) for value in node]
        if isinstance(node, dict):
            return {
                key: visit(value, depth + 1)
                for key, value in node.items()
            }
        if id(node) in seen_ids:
            return node
        seen_ids.add(id(node))

        for attribute in ("key_cache", "value_cache", "keys", "values"):
            if hasattr(node, attribute):
                try:
                    old_value = getattr(node, attribute)
                    new_value = visit(old_value, depth + 1)
                    if new_value is not old_value:
                        setattr(node, attribute, new_value)
                except Exception:
                    pass
        if hasattr(node, "layers"):
            try:
                for layer in getattr(node, "layers"):
                    visit(layer, depth + 1)
            except Exception:
                pass
        return node

    new_obj = visit(obj)
    return new_obj, count


def synthetic_qwen_kv_tensors(
    cfg: QwenKVConfig,
    seq_len: int,
    device: torch.device,
    seed: int,
    dtype: torch.dtype,
) -> List[torch.Tensor]:
    """
    Description:
    ---------------
        Generate synthetic KV tensors that match the Qwen KV geometry.

    Args:
    ---------------
        cfg: Qwen KV configuration
        seq_len: Sequence length
        device: Target device
        seed: Random seed
        dtype: Output dtype
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    tensors: List[torch.Tensor] = []
    for _layer in range(min(cfg.full_attention_layers, 4)):
        k = torch.randn(
            (1, cfg.num_key_value_heads, seq_len, cfg.head_dim),
            generator=generator,
            dtype=torch.float32,
        ).to(device)
        k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        v = torch.randn(
            (1, cfg.num_key_value_heads, seq_len, cfg.head_dim),
            generator=generator,
            dtype=torch.float32,
        ).to(device)
        tensors.append(k.to(dtype=dtype))
        tensors.append(v.to(dtype=dtype))
    return tensors


@torch.no_grad()
def embed_texts_qwen(
    model: Any,
    tokenizer: Any,
    texts: List[str],
    args: argparse.Namespace,
) -> torch.Tensor:
    """
    Description:
    ---------------
        Build mean-pooled normalized embeddings from the final Qwen hidden
        states.

    Args:
    ---------------
        model: Loaded model
        tokenizer: Loaded tokenizer
        texts: Input texts to embed
        args: Parsed command-line arguments
    """
    device = model_device(model)
    embeddings = []
    for start in tqdm(
        range(0, len(texts), args.ann_embed_batch_size),
        desc="Qwen embeddings",
    ):
        batch = texts[start : start + args.ann_embed_batch_size]
        encoded = tokenizer(
            list(batch),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.ann_embed_max_tokens,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        out = model(
            **encoded,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        if hasattr(out, "hidden_states") and out.hidden_states is not None:
            hidden = out.hidden_states[-1].float()
        elif hasattr(out, "last_hidden_state"):
            hidden = out.last_hidden_state.float()
        else:
            raise RuntimeError(
                "Model output does not expose hidden states; cannot build "
                "Qwen embeddings."
            )

        mask = encoded.get(
            "attention_mask",
            torch.ones(hidden.shape[:2], device=device),
        ).float().unsqueeze(-1)

        # Mean pooling keeps the embedding path deterministic and simple.
        embedding = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        embedding = torch.nn.functional.normalize(embedding, dim=-1)
        embeddings.append(embedding.detach().cpu())
        del out, hidden, mask, embedding, encoded
        cleanup_cuda()
    return torch.cat(embeddings, dim=0)
