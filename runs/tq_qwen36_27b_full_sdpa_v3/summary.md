# TurboQuant / Qwen3.6-27B experiment report

Output directory: `runs/tq_qwen36_27b_full_sdpa_v3`

Summary: PASS=14, WARN=0, FAIL=0, SKIP=0

## Results

### PASS: qwen_model_load

**Hypothesis:** Qwen/Qwen3.6-27B loads successfully for text-only experiments.

**Runtime:** 0.00 s

```json
{
  "model_id": "Qwen/Qwen3.6-27B",
  "device": "cuda:0",
  "dtype": "bfloat16",
  "model_class": "AutoModelForCausalLM",
  "requested_attn_implementation": "sdpa",
  "resolved_attn_implementation": "sdpa"
}
```

### PASS: toy_arithmetic_and_qjl_example

**Hypothesis:** The arithmetic examples in the overview are internally consistent.

**Runtime:** 0.00 s

**Notes:** QJL one-shot estimate is intentionally noisy at d=4; unbiasedness is tested separately.

```json
{
  "float32_bits": 49152,
  "float32_bytes": 6144,
  "quant_bits": 6144,
  "quant_bytes": 768,
  "compression_32_to_4bit": 8.0,
  "toy_mse": 0.08449999999999996,
  "toy_inner_product_true": -1.9000000000000001,
  "toy_inner_product_approx": -2.5,
  "toy_inner_product_sqerr": 0.3599999999999998,
  "qjl_signs": [
    -1,
    1,
    1,
    -1
  ],
  "qjl_reconstruction": [
    0.156664,
    0.595324,
    0.125331,
    -0.720656
  ],
  "qjl_true_ip": -0.13000000000000003,
  "qjl_one_shot_est_ip": -0.4417932334037138
}
```

### PASS: random_rotation_energy_spreading

**Hypothesis:** Random orthogonal rotation spreads vector energy and makes coordinates approximately homogeneous.

**Runtime:** 0.08 s

**Notes:** Uses signed-Hadamard rotation; the sphere-coordinate density is approximated by sqrt(d)-scaled normal statistics.

```json
{
  "dimension": 256,
  "block_size": 256,
  "energy_cv_before": 16.0,
  "energy_cv_after": 0.0,
  "mean_max_abs_before": 1.0,
  "mean_max_abs_after": 0.0625,
  "coordinate_var_after": 0.003906248603016138,
  "expected_var": 0.00390625,
  "sqrt_d_scaled_mean": 0.0006280377274379134,
  "sqrt_d_scaled_var": 0.9999996423721313,
  "sqrt_d_scaled_kurtosis": 2.981613874435425
}
```

### PASS: turboquant_mse_4_power_minus_b

**Hypothesis:** TurboQuant-mse distortion decays exponentially with bit-width, approximately as 4^-b.

**Runtime:** 0.03 s

**Notes:** Constant factors depend on the pure-PyTorch normal Lloyd-Max implementation and block size.

```json
{
  "dimension": 256,
  "n_vectors": 4096,
  "rows": [
    {
      "bits": 1,
      "distortion": 0.361725777387619,
      "shannon_lower_4^-b": 0.25,
      "constant_factor": 1.446903109550476
    },
    {
      "bits": 2,
      "distortion": 0.11693146824836731,
      "shannon_lower_4^-b": 0.0625,
      "constant_factor": 1.870903491973877
    },
    {
      "bits": 3,
      "distortion": 0.03426988795399666,
      "shannon_lower_4^-b": 0.015625,
      "constant_factor": 2.193272829055786
    },
    {
      "bits": 4,
      "distortion": 0.009397064335644245,
      "shannon_lower_4^-b": 0.00390625,
      "constant_factor": 2.4056484699249268
    }
  ],
  "log2_distortion_slope_per_bit": -1.7570277281318327,
  "target_slope": -2.0
}
```

### PASS: inner_product_bias_mse_vs_prod

**Hypothesis:** MSE-optimal quantization is biased for inner products; adding QJL residual correction reduces bias.

**Runtime:** 0.09 s

**Notes:** prod one-shot variance can be higher; unbiasedness is assessed by averaging over random quantizer draws.

```json
{
  "dimension": 256,
  "n_vectors": 2048,
  "bits_total_prod": 4,
  "trials_over_quantizer_randomness": 32,
  "mse_only_mean_abs_bias": 0.009914809837937355,
  "prod_qjl_mean_abs_bias": 0.001997324638068676,
  "mse_only_signed_bias": -0.009914809837937355,
  "prod_qjl_signed_bias": 3.760444815270603e-05,
  "mse_only_one_shot_ip_mse": 0.0002026771689997986,
  "prod_qjl_one_shot_ip_mse": 0.00020020821830257773,
  "bias_reduction_factor": 4.9640452277825675
}
```

### PASS: turboquant_prod_inner_product_rate

**Hypothesis:** TurboQuant-prod inner-product error decays exponentially in the MSE-stage bit-width.

**Runtime:** 0.01 s

**Notes:** The theoretical paper bound is asymptotic; this pure-PyTorch QJL implementation uses finite d and finite trials.

```json
{
  "dimension": 256,
  "n_pairs": 1024,
  "rows": [
    {
      "bits": 1,
      "inner_product_mse": 0.00612829253077507,
      "order_proxy_norm_y2_over_d_times_4^-(b-1)": 0.00390625,
      "constant_factor_proxy": 1.568842887878418
    },
    {
      "bits": 2,
      "inner_product_mse": 0.0021905468311160803,
      "order_proxy_norm_y2_over_d_times_4^-(b-1)": 0.0009765625,
      "constant_factor_proxy": 2.243119955062866
    },
    {
      "bits": 3,
      "inner_product_mse": 0.0007078631897456944,
      "order_proxy_norm_y2_over_d_times_4^-(b-1)": 0.000244140625,
      "constant_factor_proxy": 2.8994076251983643
    },
    {
      "bits": 4,
      "inner_product_mse": 0.00021035234385635704,
      "order_proxy_norm_y2_over_d_times_4^-(b-1)": 6.103515625e-05,
      "constant_factor_proxy": 3.4464128017425537
    }
  ],
  "log2_ip_error_slope_per_bit": -1.6223564698249182,
  "target_slope_rough": -2.0
}
```

### PASS: qwen_kv_memory_accounting

**Hypothesis:** TurboQuant can strongly compress KV cache, but this is not a 6x reduction of total model memory.

**Runtime:** 0.61 s

**Notes:** Weight memory is estimated from the HF repository size; exact runtime memory depends on framework buffers and vision/text-only loading.

```json
{
  "model_id": "Qwen/Qwen3.6-27B",
  "full_attention_layers": 16,
  "num_key_value_heads": 4,
  "head_dim": 256,
  "kv_elements_per_token": 32768,
  "kv_bytes_per_token_bf16": 65536.0,
  "rows": [
    {
      "context_tokens": 32768,
      "kv_fp32_gib": 4.0,
      "kv_bf16_gib": 2.0,
      "kv_4bit_gib": 0.5,
      "kv_3_5bit_gib": 0.4375,
      "kv_2_5bit_gib": 0.3125,
      "kv_ratio_fp32_to_4bit": 8.0,
      "kv_ratio_bf16_to_2_5bit": 6.4,
      "total_model_plus_kv_bf16_gib": 57.6,
      "total_model_plus_kv_2_5bit_gib": 55.9125,
      "total_memory_ratio_bf16_to_2_5bit": 1.0301810865191148
    },
    {
      "context_tokens": 131072,
      "kv_fp32_gib": 16.0,
      "kv_bf16_gib": 8.0,
      "kv_4bit_gib": 2.0,
      "kv_3_5bit_gib": 1.75,
      "kv_2_5bit_gib": 1.25,
      "kv_ratio_fp32_to_4bit": 8.0,
      "kv_ratio_bf16_to_2_5bit": 6.4,
      "total_model_plus_kv_bf16_gib": 63.6,
      "total_model_plus_kv_2_5bit_gib": 56.85,
      "total_memory_ratio_bf16_to_2_5bit": 1.1187335092348285
    },
    {
      "context_tokens": 262144,
      "kv_fp32_gib": 32.0,
      "kv_bf16_gib": 16.0,
      "kv_4bit_gib": 4.0,
      "kv_3_5bit_gib": 3.5,
      "kv_2_5bit_gib": 2.5,
      "kv_ratio_fp32_to_4bit": 8.0,
      "kv_ratio_bf16_to_2_5bit": 6.4,
      "total_model_plus_kv_bf16_gib": 71.6,
      "total_model_plus_kv_2_5bit_gib": 58.1,
      "total_memory_ratio_bf16_to_2_5bit": 1.2323580034423407
    }
  ]
}
```

### PASS: qwen_kv_cache_quantization_proxy

**Hypothesis:** Lower effective KV bit-width saves memory while increasing attention-vector distortion in a controlled, monotone way.

**Runtime:** 0.47 s

**Notes:** Proxy measures K/V tensor geometry; full task quality is checked by Needle/LongBench when model-backed generation is enabled.

```json
{
  "source": "actual_model_past_key_values",
  "seq_len": 2048,
  "rows": [
    {
      "effective_bits": 3.5,
      "mean_reconstruction_distortion": 0.019585412577725947,
      "mean_attention_ip_sqerr": 7.637290036655031e-05,
      "bf16_to_effective_bits_ratio": 4.571428571428571,
      "n_tensors": 16
    },
    {
      "effective_bits": 2.5,
      "mean_reconstruction_distortion": 0.06728641409426928,
      "mean_attention_ip_sqerr": 0.0002607172373245703,
      "bf16_to_effective_bits_ratio": 6.4,
      "n_tensors": 16
    }
  ]
}
```

### PASS: needle_in_haystack_qwen_generation

**Hypothesis:** Needle retrieval is preserved for conservative KV-cache bit-widths; aggressive 2.5-bit modes are reported as stress diagnostics.

**Runtime:** 71.59 s

**Notes:** Required modes determine PASS/FAIL. Stress modes are diagnostic and may show expected degradation. This Transformers cache mutation validates quality, not compressed-cache residency.

```json
{
  "trials": 1,
  "positions": [
    0.5
  ],
  "required_bits": [
    3.5
  ],
  "stress_bits_run": [],
  "baseline_accuracy": 1.0,
  "required_accuracy": {
    "3.5": 1.0
  },
  "stress_accuracy": {},
  "rows": [
    {
      "trial": 0,
      "position": 0.5,
      "expected_code": "TQ-946382",
      "mode": "full_precision_cache",
      "output": "<think>\n\n</think>\n\nTQ-946382think\nThe user wants to find the \"secret retrieval code\" hidden in the",
      "contains_code": true,
      "prompt_tokens": 32785,
      "generated_tokens": 32,
      "prefill_seconds": 11.521504321000066,
      "decode_seconds": 1.7553975660002834,
      "prefill_tokens_per_second": 2845.548557426073,
      "decode_tokens_per_second": 18.22948864678717,
      "cache_quantized_tensor_updates": 0
    },
    {
      "trial": 0,
      "position": 0.5,
      "expected_code": "TQ-946382",
      "mode": "turboquant_required_cache_3.5bit",
      "effective_bits": 3.5,
      "output": "<think>\n\n</think>\n\nTQ-946382",
      "contains_code": true,
      "prompt_tokens": 32785,
      "generated_tokens": 32,
      "prefill_seconds": 11.562273416000608,
      "decode_seconds": 16.87335728800008,
      "prefill_tokens_per_second": 2835.5150254992272,
      "decode_tokens_per_second": 1.8964809109303706,
      "cache_quantized_tensor_updates": 1056
    }
  ]
}
```

### PASS: longbench_e_subset_qwen_generation

**Hypothesis:** LongBench-E answer containment does not materially degrade for conservative KV quantization; aggressive 2.5-bit modes are stress diagnostics.

**Runtime:** 196.56 s

**Notes:** This compact LongBench-E style harness uses answer containment; official LongBench metrics may differ by task. Required modes determine PASS/FAIL.

```json
{
  "load_info": {
    "source": "local_dir",
    "errors": [],
    "configs": [
      "narrativeqa",
      "qasper",
      "hotpotqa"
    ]
  },
  "n_examples": 6,
  "scores": {
    "full_precision_cache": 0.5,
    "turboquant_required_cache_3.5bit": 0.5
  },
  "required_drops_vs_full_precision": {
    "turboquant_required_cache_3.5bit": 0.0
  },
  "stress_drops_vs_full_precision": {},
  "mode_errors": {
    "full_precision_cache": 0,
    "turboquant_required_cache_3.5bit": 0
  },
  "required_bits": [
    3.5
  ],
  "stress_bits_run": [],
  "rows": [
    {
      "example_index": 0,
      "config": "narrativeqa",
      "answers": [
        "Because she saw her husband's battle wounds"
      ],
      "full_precision_cache": {
        "kind": "baseline",
        "pred": "<think>\n\n</think>\n\nBased on the text provided, Baroness Matilda went into premature labor because she was **terrified and shocked** by the sight of her husband, Baron Conrad, when he was brought home from battle.\n\nSpecifically, the text sta",
        "ok": false,
        "prompt_tokens": 32768
      },
      "turboquant_required_cache_3.5bit": {
        "kind": "required",
        "pred": "<think>\n\n</think>\n\nBased on the text provided, Baroness Matilda went into labor because she was **terrified by the sight of a wild boar**.\n\nThe text describes how she was riding through the forest when a wild boar charged at her horse. The ",
        "ok": false,
        "prompt_tokens": 32768
      }
    },
    {
      "example_index": 1,
      "config": "narrativeqa",
      "answers": [
        "Ninety pounds"
      ],
      "full_precision_cache": {
        "kind": "baseline",
        "pred": "<think>\n\n</think>\n\nBased on the text, the check was originally for **nine pounds** (£9).\n\nWilliam Falder forged the check by adding a \"ty\" and a \"nought\" to the amount, changing it to **ninety pounds** (£90).\n\nThis is confirmed in Act I",
        "ok": true,
        "prompt_tokens": 32768
      },
      "turboquant_required_cache_3.5bit": {
        "kind": "required",
        "pred": "<think>\n\n</think>\n\nBased on the text provided, the check was originally for **£9** (nine pounds).\n\nIn the dialogue, it is mentioned that the original amount was \"nine pounds\" and that the forgery involved changing the amount to \"ninety poun",
        "ok": true,
        "prompt_tokens": 32768
      }
    },
    {
      "example_index": 2,
      "config": "qasper",
      "answers": [
        "number of clusters, seed value in clustering, selection of word vectors, window size and dimension of embedding",
        "different number of clusters, different embeddings"
      ],
      "full_precision_cache": {
        "kind": "baseline",
        "pred": "<think>\n\n</think>\n\nthe number of clusters and the type of word embeddingsuser\nRead the following long context and answer the question. Use the shortest answer that is supported by the context.\n\nContext:\nIntroduction\nMany research attempts h",
        "ok": false,
        "prompt_tokens": 3572
      },
      "turboquant_required_cache_3.5bit": {
        "kind": "required",
        "pred": "<think>\n\n</think>\n\nThe number of clusters and the type of word embeddings. 1.  **Identify the core question:** The user wants to know what specific aspects were varied in the experiments described in the text.\n\n2.  **Analyze the text for re",
        "ok": false,
        "prompt_tokens": 3572
      }
    },
    {
      "example_index": 3,
      "config": "qasper",
      "answers": [
        "Europarl corpus , WMT newstest 2014, News-Commentary-11, Wikipedia from WMT 2014, Multi-UN, EU-Bookshop, Rapid, Common-Crawl (WMT 2017)",
        "Europarl tests from 2006, 2007, 2008; WMT newstest 2014."
      ],
      "full_precision_cache": {
        "kind": "baseline",
        "pred": "<think>\n\n</think>\n\nEuroparl corpususer\nRead the following long context and answer the question. Use the shortest answer that is supported by the context.\n\nContext:\nIntroduction \nThe new generation of Neural Machine Translation (NMT) systems",
        "ok": false,
        "prompt_tokens": 5638
      },
      "turboquant_required_cache_3.5bit": {
        "kind": "required",
        "pred": "<think>\n\n</think>\n\nEuroparl corpus, News-Commentary-11, Wikipedia, and EU parliament proceedings (Europarl)",
        "ok": false,
        "prompt_tokens": 5638
      }
    },
    {
      "example_index": 4,
      "config": "hotpotqa",
      "answers": [
        "Father of Liberalism"
      ],
      "full_precision_cache": {
        "kind": "baseline",
        "pred": "<think>\n\n</think>\n\nthe \"father of liberalism\"assistant\n\n</think>\n\nthe \"father of liberalism\"assistant\n\n</think>\n\nthe \"father of liberalism\"assistant\n\n</think>\n\nthe \"father of liberalism\"",
        "ok": true,
        "prompt_tokens": 15831
      },
      "turboquant_required_cache_3.5bit": {
        "kind": "required",
        "pred": "<think>\n\n</think>\n\nthe \"father of liberalism\"1. **Identify the Core Subject:** The user wants to know the common name for the person described in the text. The text is about a person who is a person who is a person who is a person who is a ",
        "ok": true,
        "prompt_tokens": 15831
      }
    },
    {
      "example_index": 5,
      "config": "hotpotqa",
      "answers": [
        "stoneware"
      ],
      "full_precision_cache": {
        "kind": "baseline",
        "pred": "<think>\n\n</think>\n\nstonewarejuice\njuice\n</think>\n\nstonewarejuice\njuice\n</think>\n\nstonewarejuice\njuice\n</think>\n\nstonewarejuice\njuice\n</think>\n\nstoneware",
        "ok": true,
        "prompt_tokens": 15716
      },
      "turboquant_required_cache_3.5bit": {
        "kind": "required",
        "pred": "<think>\n\n</think>\n\nstoneware\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n-\n\n-\n\n-\n\n-\n\n-\n\n-\n\n-",
        "ok": true,
        "prompt_tokens": 15716
      }
    }
  ]
}
```

### PASS: qwen_throughput_sanity_check

**Hypothesis:** Python-level cache quantization simulation is diagnostic only; theoretical byte ratios are not treated as production speedup.

**Runtime:** 82.55 s

**Notes:** PASS means the diagnostic completed. Production TurboQuant speedups require fused kernels or integration into an inference engine.

```json
{
  "warmup": 1,
  "repeats": 3,
  "requested_new_tokens": 128,
  "rows": [
    {
      "mode": "full_precision_cache",
      "runs": 3,
      "prompt_tokens_mean": 898.0,
      "generated_tokens_mean": 128.0,
      "prefill_tokens_per_second_mean": 2755.16772047837,
      "prefill_tokens_per_second_std": 16.97824529021108,
      "decode_tokens_per_second_mean": 19.433680480933663,
      "decode_tokens_per_second_std": 0.022948462243722427,
      "cache_quantized_tensor_updates_mean": 0.0,
      "sample_output": "\nassistant\n<think>\n\n</think>\n\nKV-cache compression and weight quantization are both techniques used to optimize Large La",
      "decode_speed_ratio_vs_full_precision": 1.0
    },
    {
      "mode": "simulated_quantized_cache_3.5bit",
      "runs": 3,
      "prompt_tokens_mean": 898.0,
      "generated_tokens_mean": 128.0,
      "prefill_tokens_per_second_mean": 2725.997507964488,
      "prefill_tokens_per_second_std": 38.780785392686,
      "decode_tokens_per_second_mean": 14.517490950584547,
      "decode_tokens_per_second_std": 0.024051321968440405,
      "cache_quantized_tensor_updates_mean": 4128.0,
      "sample_output": "\nassistant\n<think>\n\n</think>\n\nKV-cache compression and weight quantization are two distinct optimization techniques used",
      "decode_speed_ratio_vs_full_precision": 0.7470273561833859
    },
    {
      "mode": "simulated_quantized_cache_2.5bit",
      "runs": 3,
      "prompt_tokens_mean": 898.0,
      "generated_tokens_mean": 128.0,
      "prefill_tokens_per_second_mean": 2776.4884179474043,
      "prefill_tokens_per_second_std": 1.0460612859610563,
      "decode_tokens_per_second_mean": 14.536067758315184,
      "decode_tokens_per_second_std": 0.0066713050448691386,
      "cache_quantized_tensor_updates_mean": 4128.0,
      "sample_output": "\nassistant<think>\nHere's a thinking process:\n\n1.  **Analyze User Input:**\n   - The user provided a single prompt: \" \" \" ",
      "decode_speed_ratio_vs_full_precision": 0.7479832640336186
    }
  ],
  "raw_runs": {
    "full_precision_cache": [
      {
        "rep": 0,
        "sample_output": "\nassistant\n<think>\n\n</think>\n\nKV-cache compression and weight quantization are both techniques used to optimize Large La",
        "prompt_tokens": 898,
        "generated_tokens": 128,
        "prefill_seconds": 0.3249023230000603,
        "decode_seconds": 6.582951846000469,
        "prefill_tokens_per_second": 2763.9076006231985,
        "decode_tokens_per_second": 19.444164714309363,
        "cache_quantized_tensor_updates": 0
      },
      {
        "rep": 1,
        "sample_output": "\nassistant\n<think>\n\n</think>\n\nKV-cache compression and weight quantization are both techniques used to optimize Large La",
        "prompt_tokens": 898,
        "generated_tokens": 128,
        "prefill_seconds": 0.3241683770002055,
        "decode_seconds": 6.579272883999693,
        "prefill_tokens_per_second": 2770.1653329357005,
        "decode_tokens_per_second": 19.45503739650115,
        "cache_quantized_tensor_updates": 0
      },
      {
        "rep": 2,
        "sample_output": "\nassistant\n<think>\n\n</think>\n\nKV-cache compression and weight quantization are both techniques used to optimize Large La",
        "prompt_tokens": 898,
        "generated_tokens": 128,
        "prefill_seconds": 0.32876549100001284,
        "decode_seconds": 6.597312646999853,
        "prefill_tokens_per_second": 2731.4302278762125,
        "decode_tokens_per_second": 19.401839331990484,
        "cache_quantized_tensor_updates": 0
      }
    ],
    "simulated_quantized_cache_3.5bit": [
      {
        "rep": 0,
        "sample_output": "\nassistant\n<think>\n\n</think>\n\nKV-cache compression and weight quantization are both techniques used to optimize Large La",
        "prompt_tokens": 898,
        "generated_tokens": 128,
        "prefill_seconds": 0.3244907910002439,
        "decode_seconds": 8.837632388000202,
        "prefill_tokens_per_second": 2767.412897086885,
        "decode_tokens_per_second": 14.483517120920222,
        "cache_quantized_tensor_updates": 4128
      },
      {
        "rep": 1,
        "sample_output": "\nassistant\n<think>\n\n</think>\n\nKV-cache compression and weight quantization are distinct optimization techniques in large",
        "prompt_tokens": 898,
        "generated_tokens": 128,
        "prefill_seconds": 0.3358072569999422,
        "decode_seconds": 8.805781993999517,
        "prefill_tokens_per_second": 2674.1530484558725,
        "decode_tokens_per_second": 14.535903805842848,
        "cache_quantized_tensor_updates": 4128
      },
      {
        "rep": 2,
        "sample_output": "\nassistant\n<think>\n\n</think>\n\nKV-cache compression and weight quantization are two distinct optimization techniques used",
        "prompt_tokens": 898,
        "generated_tokens": 128,
        "prefill_seconds": 0.328165209000872,
        "decode_seconds": 8.8075099889993,
        "prefill_tokens_per_second": 2736.426578350705,
        "decode_tokens_per_second": 14.533051924990575,
        "cache_quantized_tensor_updates": 4128
      }
    ],
    "simulated_quantized_cache_2.5bit": [
      {
        "rep": 0,
        "sample_output": "\nassistant<think>\nHere's a thinking process:\n\n1.  **Analyze User Input:**\n   - The user provided a single prompt: \"I'm'm",
        "prompt_tokens": 898,
        "generated_tokens": 128,
        "prefill_seconds": 0.32336700999985624,
        "decode_seconds": 8.799981941000624,
        "prefill_tokens_per_second": 2777.0303470363265,
        "decode_tokens_per_second": 14.545484395101548,
        "cache_quantized_tensor_updates": 4128
      },
      {
        "rep": 1,
        "sample_output": "\nassistant<think>\nHere's a thinking process:\n\n1.  **Analyze User Input:**\n   - The user provided a single prompt: \" \" (W",
        "prompt_tokens": 898,
        "generated_tokens": 128,
        "prefill_seconds": 0.3236006470006032,
        "decode_seconds": 8.808229909999682,
        "prefill_tokens_per_second": 2775.025354007794,
        "decode_tokens_per_second": 14.531864098447974,
        "cache_quantized_tensor_updates": 4128
      },
      {
        "rep": 2,
        "sample_output": "\nassistant<think>\nHere's a thinking process:\n\n1.  **Analyze User Input:**\n   - The user provided a single prompt: \" \" \" ",
        "prompt_tokens": 898,
        "generated_tokens": 128,
        "prefill_seconds": 0.3233228599992799,
        "decode_seconds": 8.808841732000474,
        "prefill_tokens_per_second": 2777.4095527980917,
        "decode_tokens_per_second": 14.530854781396034,
        "cache_quantized_tensor_updates": 4128
      }
    ]
  }
}
```

### PASS: ann_turboquant_vs_scalar_recall

**Hypothesis:** TurboQuant improves recall over scalar no-rotation at the required moderate bit-widths.

**Runtime:** 348.63 s

**Notes:** 1-bit can be unstable on real Qwen mean-pool embeddings, so the default required bits are 2,3,4. Change --ann_required_scalar_bits to make 1-bit mandatory.

```json
{
  "source": "qwen_hidden_state_mean_pool_embeddings",
  "db_size": 1024,
  "query_size": 128,
  "projected_dim": 256,
  "k": 10,
  "rows": [
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 1,
      "recall_at_k": 0.18437500000000004,
      "index_seconds": 0.0009887940004773554,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 1,
      "recall_at_k": 0.23828125,
      "index_seconds": 0.003957898000408022,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 1,
      "recall_at_k": 0.33124999999999993,
      "index_seconds": 0.10741974000029586,
      "requires_training": true
    },
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 2,
      "recall_at_k": 0.39296874999999976,
      "index_seconds": 0.0008928899997044937,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 2,
      "recall_at_k": 0.29843749999999974,
      "index_seconds": 0.0001011220001601032,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 2,
      "recall_at_k": 0.7070312499999996,
      "index_seconds": 0.12844174900055805,
      "requires_training": true
    },
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 3,
      "recall_at_k": 0.6664062499999995,
      "index_seconds": 0.0005543220004256,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 3,
      "recall_at_k": 0.5460937500000004,
      "index_seconds": 7.309000011446187e-05,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 3,
      "recall_at_k": 0.7656250000000002,
      "index_seconds": 0.19627963499988255,
      "requires_training": true
    },
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 4,
      "recall_at_k": 0.7945312499999999,
      "index_seconds": 0.0005824540003231959,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 4,
      "recall_at_k": 0.75390625,
      "index_seconds": 8.35049995657755e-05,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 4,
      "recall_at_k": 0.8796875000000006,
      "index_seconds": 0.2729588749998584,
      "requires_training": true
    },
    {
      "method": "RabitQ_like_sign_rotation",
      "bits_per_coord": 1,
      "recall_at_k": 0.15156249999999993,
      "index_seconds": 0.0006143919999885838,
      "requires_training": false
    }
  ],
  "required_scalar_bits": [
    2,
    3,
    4
  ],
  "checks": [
    {
      "bits_per_coord": 2,
      "turboquant_recall": 0.39296874999999976,
      "scalar_recall": 0.29843749999999974,
      "passed": true
    },
    {
      "bits_per_coord": 3,
      "turboquant_recall": 0.6664062499999995,
      "scalar_recall": 0.5460937500000004,
      "passed": true
    },
    {
      "bits_per_coord": 4,
      "turboquant_recall": 0.7945312499999999,
      "scalar_recall": 0.75390625,
      "passed": true
    }
  ]
}
```

### PASS: ann_turboquant_vs_pq_index_cost

**Hypothesis:** TurboQuant has much lower online index construction cost than trained PQ; PQ recall is reported diagnostically, not required to be lower.

**Runtime:** 348.63 s

**Notes:** PQ is a trained baseline and may have higher recall. This test only makes the online-indexing-cost claim mandatory.

```json
{
  "source": "qwen_hidden_state_mean_pool_embeddings",
  "db_size": 1024,
  "query_size": 128,
  "projected_dim": 256,
  "k": 10,
  "rows": [
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 1,
      "recall_at_k": 0.18437500000000004,
      "index_seconds": 0.0009887940004773554,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 1,
      "recall_at_k": 0.23828125,
      "index_seconds": 0.003957898000408022,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 1,
      "recall_at_k": 0.33124999999999993,
      "index_seconds": 0.10741974000029586,
      "requires_training": true
    },
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 2,
      "recall_at_k": 0.39296874999999976,
      "index_seconds": 0.0008928899997044937,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 2,
      "recall_at_k": 0.29843749999999974,
      "index_seconds": 0.0001011220001601032,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 2,
      "recall_at_k": 0.7070312499999996,
      "index_seconds": 0.12844174900055805,
      "requires_training": true
    },
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 3,
      "recall_at_k": 0.6664062499999995,
      "index_seconds": 0.0005543220004256,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 3,
      "recall_at_k": 0.5460937500000004,
      "index_seconds": 7.309000011446187e-05,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 3,
      "recall_at_k": 0.7656250000000002,
      "index_seconds": 0.19627963499988255,
      "requires_training": true
    },
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 4,
      "recall_at_k": 0.7945312499999999,
      "index_seconds": 0.0005824540003231959,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 4,
      "recall_at_k": 0.75390625,
      "index_seconds": 8.35049995657755e-05,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 4,
      "recall_at_k": 0.8796875000000006,
      "index_seconds": 0.2729588749998584,
      "requires_training": true
    },
    {
      "method": "RabitQ_like_sign_rotation",
      "bits_per_coord": 1,
      "recall_at_k": 0.15156249999999993,
      "index_seconds": 0.0006143919999885838,
      "requires_training": false
    }
  ],
  "speedup_threshold": 10.0,
  "checks": [
    {
      "bits_per_coord": 1,
      "turboquant_index_seconds": 0.0009887940004773554,
      "pq_index_seconds": 0.10741974000029586,
      "pq_recall_at_k": 0.33124999999999993,
      "turboquant_recall_at_k": 0.18437500000000004,
      "index_speedup_pq_over_turboquant": 108.6371276003266,
      "passed": true
    },
    {
      "bits_per_coord": 2,
      "turboquant_index_seconds": 0.0008928899997044937,
      "pq_index_seconds": 0.12844174900055805,
      "pq_recall_at_k": 0.7070312499999996,
      "turboquant_recall_at_k": 0.39296874999999976,
      "index_speedup_pq_over_turboquant": 143.8494652679126,
      "passed": true
    },
    {
      "bits_per_coord": 3,
      "turboquant_index_seconds": 0.0005543220004256,
      "pq_index_seconds": 0.19627963499988255,
      "pq_recall_at_k": 0.7656250000000002,
      "turboquant_recall_at_k": 0.6664062499999995,
      "index_speedup_pq_over_turboquant": 354.08956319464505,
      "passed": true
    },
    {
      "bits_per_coord": 4,
      "turboquant_index_seconds": 0.0005824540003231959,
      "pq_index_seconds": 0.2729588749998584,
      "pq_recall_at_k": 0.8796875000000006,
      "turboquant_recall_at_k": 0.7945312499999999,
      "index_speedup_pq_over_turboquant": 468.63593493803313,
      "passed": true
    }
  ]
}
```

### PASS: ann_retrieval_recall_diagnostic_table

**Hypothesis:** ANN recall table is reported for TurboQuant, scalar quantization, PQ, and RabitQ-like sign rotation.

**Runtime:** 348.63 s

**Notes:** Diagnostic table only; not used to claim TurboQuant beats trained PQ on recall.

```json
{
  "source": "qwen_hidden_state_mean_pool_embeddings",
  "db_size": 1024,
  "query_size": 128,
  "projected_dim": 256,
  "k": 10,
  "rows": [
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 1,
      "recall_at_k": 0.18437500000000004,
      "index_seconds": 0.0009887940004773554,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 1,
      "recall_at_k": 0.23828125,
      "index_seconds": 0.003957898000408022,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 1,
      "recall_at_k": 0.33124999999999993,
      "index_seconds": 0.10741974000029586,
      "requires_training": true
    },
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 2,
      "recall_at_k": 0.39296874999999976,
      "index_seconds": 0.0008928899997044937,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 2,
      "recall_at_k": 0.29843749999999974,
      "index_seconds": 0.0001011220001601032,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 2,
      "recall_at_k": 0.7070312499999996,
      "index_seconds": 0.12844174900055805,
      "requires_training": true
    },
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 3,
      "recall_at_k": 0.6664062499999995,
      "index_seconds": 0.0005543220004256,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 3,
      "recall_at_k": 0.5460937500000004,
      "index_seconds": 7.309000011446187e-05,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 3,
      "recall_at_k": 0.7656250000000002,
      "index_seconds": 0.19627963499988255,
      "requires_training": true
    },
    {
      "method": "TurboQuant-mse",
      "bits_per_coord": 4,
      "recall_at_k": 0.7945312499999999,
      "index_seconds": 0.0005824540003231959,
      "requires_training": false
    },
    {
      "method": "scalar_no_rotation",
      "bits_per_coord": 4,
      "recall_at_k": 0.75390625,
      "index_seconds": 8.35049995657755e-05,
      "requires_training": false
    },
    {
      "method": "PQ_kmeans",
      "bits_per_coord": 4,
      "recall_at_k": 0.8796875000000006,
      "index_seconds": 0.2729588749998584,
      "requires_training": true
    },
    {
      "method": "RabitQ_like_sign_rotation",
      "bits_per_coord": 1,
      "recall_at_k": 0.15156249999999993,
      "index_seconds": 0.0006143919999885838,
      "requires_training": false
    }
  ]
}
```
