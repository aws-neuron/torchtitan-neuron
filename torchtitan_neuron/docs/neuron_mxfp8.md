# Neuron MXFP8 (trn3)

MXFP8 training for Llama3, Qwen3, DeepSeek-V3 and GPT-OSS on AWS Trainium trn3
(NeuronCore-v4), on torchao with Neuron MXFP8 support. On trn3 the core
`MXFP8LinearConverter` delegates to `NeuronMXFP8LinearConverter`, which swaps in the
Neuron fused MXFP8 linear.

## Requirements
Trn3 hardware, torchao with Neuron MXFP8 support

## Usage

Each MXFP8 recipe name ends in `_mxfp8`; most are the bf16 recipe of the same name
without the suffix, plus an MXFP8 converter. The converter swaps the in-layer `Linear`
modules for the Neuron fused MXFP8 linear (`NeuronMXFP8FusedLinear`): NKI lowering,
wrapX layout, two-GEMM backward. The LM head and embeddings stay bf16. MoE recipes also
move the routed experts to the NKI MXFP8 MoE kernels (1x32 layout). Some recipes also
change TP or batch size from the bf16 recipe (the trn3 MXFP8 speed settings).

The converted linears are picked by FQN pattern, from
`torchtitan_neuron/models/common/recipes.py`:

| Constant | Patterns | Used by |
| --- | --- | --- |
| `MXFP8_LAYER_LINEAR_FQNS` | `layers` | dense Llama3 and Qwen3: attention and FFN |
| `MXFP8_ATTENTION_FQNS` | `attention` | Qwen3 MoE and GPT-OSS: attention only; the router stays bf16 |
| `MXFP8_DEEPSEEK_V3_TP4_FQNS` | `attention.wq`, `attention.wkv_b`, `attention.wo`, `shared_experts` | DeepSeek-V3 at TP4 |

MXFP8 is gated on trn3 (`has_neuron_capability("mxfp8")`); off trn3 the converter or
linear raises a clear `ValueError`.

### FSDP2 recipes

| `--module` | `--config` |
| --- | --- |
| `torchtitan_neuron.models.llama3` | `llama3_8b_sac_eager_mxfp8`, `llama3_8b_sac_compile_mxfp8`, `llama3_8b_fullac_eager_mxfp8`, `llama3_70b_fullac_eager_mxfp8`, `llama3_70b_fullac_compile_mxfp8` |
| `torchtitan_neuron.models.qwen3` | dense: `qwen3_0_6b_tp1_fsdp64_sac_eager_mxfp8`, `qwen3_0_6b_tp1_fsdp64_fullac_compile_mxfp8`, `qwen3_1_7b_tp1_fsdp64_fullac_{eager,compile}_mxfp8`, `qwen3_4b_tp4_fsdp16_sac_{eager,compile}_mxfp8`, `qwen3_8b_tp1_fsdp64_fullac_{eager,compile}_mxfp8`, `qwen3_14b_tp4_fsdp16_fullac_{eager,compile}_mxfp8`, `qwen3_32b_tp4_fsdp16_fullac_{eager,compile}_mxfp8`, `qwen3_8b_mxfp8`; MoE: `qwen3_30b_a3b_nki_fullac_{eager,compile}_mxfp8`, `qwen3_30b_a3b_nki_tp2_fsdp32_sac_{eager,compile}_mxfp8`, `qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_{,compile_}mxfp8`, `qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile_mxfp8`, `qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile_mxfp8`, `qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile_mxfp8` |
| `torchtitan_neuron.models.deepseek_v3` | `deepseek_v3_16b_neuron_tp4_fsdp16_mxfp8` |
| `torchtitan_neuron.models.gpt_oss` | `gpt_oss_20b_nki_tp2_fsdp32_mxfp8`, `gpt_oss_20b_nki_tp2_fsdp32_eager_mxfp8` |

```bash
NGPU=64 MODULE=torchtitan_neuron.models.qwen3 \
  CONFIG=qwen3_8b_tp1_fsdp64_fullac_compile_mxfp8 ./run_train.sh
```

### SimpleFSDP recipes

Most SimpleFSDP `_mxfp8` recipes pre-quantize their weights: each rank quantizes its
own weight shard before the DP all-gather, so the gather moves FP8 plus E8M0 scales
instead of bf16. This path uses the 1x32 layout, and the dense recipes also use the
fused dual-GEMM backward. It needs each local weight shard to keep a dim divisible by
`dp_shard_degree * 32`. Each of these `_mxfp8` recipes returns its `_mxfp8_wprequant`
sibling.

The rest use the same converters as the FSDP2 recipes (wrapX layout): the weights are
not pre-quantized, each DP all-gather moves bf16, and the quantize runs inside the GEMM.

| `--module` | Pre-quantized `_mxfp8` (= `_mxfp8_wprequant`) | wrapX `_mxfp8` |
| --- | --- | --- |
| `torchtitan_neuron.experiments.graph_trainer.llama3` | `simple_fsdp_llama3_8b_mxfp8`, `simple_fsdp_llama3_70b_fullac_mxfp8_wprequant` | `simple_fsdp_llama3_70b_fullac_mxfp8`, `simple_fsdp_llama3_8b_fullac_mxfp8` |
| `torchtitan_neuron.experiments.graph_trainer.qwen3` | dense: `simple_fsdp_qwen3_1_7b_tp1_fsdp64_fullac_mxfp8`, `simple_fsdp_qwen3_4b_tp4_fsdp16_sac_mxfp8`, `simple_fsdp_qwen3_8b_tp1_fsdp64_fullac_mxfp8`, `simple_fsdp_qwen3_14b_tp4_fsdp16_fullac_mxfp8`, `simple_fsdp_qwen3_32b_tp4_fsdp16_fullac_mxfp8`, `simple_fsdp_qwen3_32b_tp4_fsdp16_sac_mxfp8`; MoE: `qwen3_30b_a3b_nki_fullac_simplefsdp_mxfp8`, `qwen3_30b_a3b_nki_tp2_fsdp32_sac_simplefsdp_mxfp8`, `qwen3_235b_6layers_{ep64,ep128}_nle1_tp4_neuron_ep_compile_simplefsdp_mxfp8`, `qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile_simplefsdp_mxfp8`, `qwen3_235b_6layers_{ep64,ep128}_nle1_tp4_neuron_ep_pp2_compile_simplefsdp_mxfp8`, `qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile_simplefsdp_mxfp8` | `simple_fsdp_qwen3_0_6b_tp1_fsdp64_fullac_mxfp8` |
| `torchtitan_neuron.experiments.graph_trainer.deepseek_v3` | `simple_fsdp_deepseek_v3_16b_nki_tp4_fsdp16_mxfp8` | |
| `torchtitan_neuron.experiments.graph_trainer.gpt_oss` | | `simple_fsdp_gpt_oss_20b_nki_tp2_fsdp32_mxfp8` |

The Qwen3-235B ones pre-quantize the attention linears only: the neuron_ep experts have
no pre-quantized path, so they keep bf16 weights.

The MoE recipes cover every model, recipe and mode the pipeline tests; the Qwen3-235B
PP2 recipes have SimpleFSDP MXFP8 configs only. The Qwen3-235B 6-layer NLE2 SimpleFSDP
one has no bf16 recipe of its own: it is the FSDP2 NLE2 recipe on SimpleFSDP. The Qwen3-30B TP2 and GPT-OSS TP2
configs (and `gpt_oss_20b_nki_tp2_fsdp32_eager_mxfp8`) have no bf16 recipe of their
own: they are the TP4 recipes at the TP2 pipeline setup, on their own tuning.

`simple_fsdp_qwen3_32b_tp4_fsdp16_sac_mxfp8` also has `_wrapx` (wrapX, weights not
pre-quantized, local batch 1) and `_mlir` (MLIR lowering) siblings.

```bash
NGPU=64 MODULE=torchtitan_neuron.experiments.graph_trainer.qwen3 \
  CONFIG=simple_fsdp_qwen3_32b_tp4_fsdp16_fullac_mxfp8 ./run_train.sh

NGPU=64 MODULE=torchtitan_neuron.experiments.graph_trainer.qwen3 \
  CONFIG=simple_fsdp_qwen3_0_6b_tp1_fsdp64_fullac_mxfp8 ./run_train.sh
```

### Eager MoE recipes with MLIR linears

`with_mxfp8(..., linear_lowering="mlir")` lowers the converted linears through MLIR
instead of the NKI kernels; the routed experts still run on the NKI MXFP8 MoE kernels.
Each of these eager recipes is its `_mxfp8` sibling with only that change:

| `--module` | `--config` |
| --- | --- |
| `torchtitan_neuron.models.qwen3` | `qwen3_30b_a3b_nki_fullac_eager_mxfp8_mlir`, `qwen3_30b_a3b_nki_tp2_fsdp32_sac_eager_mxfp8_mlir` |
| `torchtitan_neuron.models.deepseek_v3` | `deepseek_v3_16b_neuron_tp4_fsdp16_eager_mxfp8_mlir` (the compiled `deepseek_v3_16b_neuron_tp4_fsdp16_mxfp8` without torch.compile) |
| `torchtitan_neuron.models.gpt_oss` | `gpt_oss_20b_nki_tp2_fsdp32_eager_mxfp8_mlir` |

### MoE kernel tunings

The MoE recipes run the MXFP8 MoE kernels with a shipped tuning (per-block-size matmul
configs) from `torchtitan_neuron/models/common/mxfp8_moe_tunings/`, passed as
`moe_tuning=` to `with_mxfp8` / `apply_moe_mxfp8`. A tuning depends only on the
expert-kernel shapes and the weight mode, so its name gives the model, TP degree,
block size and layout, with `_prequant` for pre-quantized expert weights (e.g.
`qwen3_30b_a3b_tp4_b512_1x32_prequant`); FSDP2 and SimpleFSDP, eager and compile
recipes of the same shapes share one. Without `moe_tuning` the kernels use their
defaults. Every MoE MXFP8 recipe ships its tuning, and the pipeline launches these
recipes as they are, so the tuning applies to the tests.

## Tests

trn3-gated unit tests:

```bash
python -m pytest \
  torchtitan_neuron/tests/test_mxfp8_numerics.py \
  torchtitan_neuron/tests/test_capability.py \
  torchtitan_neuron/tests/test_metrics_mfu.py
```

Recipe contract tests (FQNs, wrapX, speed settings; trn3-gated where the converter
build needs the device):

```bash
python -m pytest \
  torchtitan_neuron/tests/models/llama3 \
  torchtitan_neuron/tests/models/qwen3/test_trainer_config_registry.py \
  torchtitan_neuron/tests/models/qwen3/test_graph_trainer_config_registry.py \
  torchtitan_neuron/tests/models/deepseek_v3 \
  torchtitan_neuron/tests/models/gpt_oss \
  torchtitan_neuron/tests/models/common/test_mxfp8_moe_tunings.py
```
