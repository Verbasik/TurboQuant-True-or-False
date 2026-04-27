from __future__ import annotations

# Standard library imports
from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class ExperimentResult:
    """
    Description:
    ---------------
        Store the outcome of a single experiment execution.

    Args:
    ---------------
        name: Human-readable experiment identifier
        hypothesis: Hypothesis validated by the experiment
        status: Final execution status
        metrics: Structured metrics collected during the run
        notes: Optional explanatory notes
        seconds: Execution duration in seconds
    """

    name: str
    hypothesis: str
    status: str
    metrics: Dict[str, Any]
    notes: str = ""
    seconds: float = 0.0


@dataclass
class QwenKVConfig:
    """
    Description:
    ---------------
        Represent the Qwen attributes needed for KV-cache calculations and
        model-backed experiments.

    Args:
    ---------------
        model_id: Hugging Face model identifier
        hidden_size: Transformer hidden size
        num_hidden_layers: Total number of transformer layers
        full_attention_layers: Number of full-attention layers
        num_key_value_heads: Number of KV heads
        head_dim: Per-head hidden dimension
        dtype_bytes: Bytes consumed by one scalar value
        max_position_embeddings: Maximum supported context size
        model_weight_gib_estimate: Estimated model weight size in GiB
    """

    model_id: str
    hidden_size: int = 5120
    num_hidden_layers: int = 64
    full_attention_layers: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    dtype_bytes: int = 2
    max_position_embeddings: int = 262144
    model_weight_gib_estimate: float = 55.6

    @property
    def kv_elements_per_token(self) -> int:
        """
        Description:
        ---------------
            Return the number of KV scalars stored for a single token.

        Args:
        ---------------
            None.
        """
        return (
            self.full_attention_layers
            * 2
            * self.num_key_value_heads
            * self.head_dim
        )

    def kv_bytes_per_token(self, bits_per_value: float) -> float:
        """
        Description:
        ---------------
            Convert an effective bit-width into bytes consumed by one token.

        Args:
        ---------------
            bits_per_value: Effective number of bits per KV scalar
        """
        return self.kv_elements_per_token * bits_per_value / 8.0
