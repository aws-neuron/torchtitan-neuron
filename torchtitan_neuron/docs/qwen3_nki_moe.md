# Qwen3 NKI MoE

The Neuron Qwen3 registries replace the standard mixture-of-experts
implementation with the Qwen3 NKI MoE kernel. They provide recipes for both
Trainer and GraphTrainer.

## Neuron components

`torchtitan_neuron.models.qwen3.config_registry` constructs Qwen3 with:

- [causal SDPA attention](neuron_attention_backends.md#sdpa)
- the sequential RoPE prefix-cache path, which avoids a per-position gather
- `NKIMoE.Config` in place of the standard MoE implementation
- the compiled gradient-norm override when model compilation is enabled

The launchable NKI MoE recipes documented below use the Qwen3 `30B-A3B`
model preset.

Attention remains SDPA when NKI MoE is enabled. Documents packed into the
same sequence can attend across document boundaries; see
[packed-document behavior](neuron_attention_backends.md#packed-document-behavior)
before choosing a data pipeline.

## Trainer recipes

Run Trainer with model compilation disabled:

```bash
python -m torchtitan.train \
  --module torchtitan_neuron.models.qwen3.config_registry \
  --config qwen3_30b_a3b_nki_fullac_eager \
  --hf_assets_path=./assets/hf/Qwen3-30B-A3B
```

Run Trainer with the Neuron compilation backend:

```bash
python -m torchtitan.train \
  --module torchtitan_neuron.models.qwen3.config_registry \
  --config qwen3_30b_a3b_nki_fullac_compile \
  --hf_assets_path=./assets/hf/Qwen3-30B-A3B
```

## GraphTrainer recipe

The GraphTrainer recipe uses SimpleFSDP and Neuron JIT compilation:

```bash
python -m torchtitan.train \
  --module torchtitan_neuron.experiments.graph_trainer.qwen3.config_registry \
  --config qwen3_30b_a3b_nki_fullac_simplefsdp \
  --hf_assets_path=./assets/hf/Qwen3-30B-A3B \
  --parallelism.tensor_parallel_degree=4 \
  --parallelism.data_parallel_shard_degree=-1 \
  --parallelism.enable_async_tensor_parallel
```

## Global-batch load-balancing loss

Qwen3's global-batch load-balancing loss (`load_balancing="global_aux_loss"`)
replaces the default expert bias. Each MoE layer adds
`load_balance_coeff * E * sum_i f_i * P_i`, where `f_i` is the fraction of
routed tokens assigned to expert `i` (from token counts summed over the data-
and context-parallel ranks) and `P_i` is expert `i`'s mean router probability
over the global batch. To enable it on a
Qwen3 configuration, apply
`torchtitan.models.qwen3.config_registry.use_global_batch_lbl`. It is refused
with a non-default `spmd_backend`, GraphTrainer EP overlap, and precompile.

## MXFP8 experts

`NeuronMXFP8GroupedExpertsConverter`
(`torchtitan_neuron.components.quantization.mx_moe`) moves a recipe's experts
onto nkilib's MXFP8 MoE forward and backward kernels
(`torchtitan_neuron.models.common.nki_mxfp8_utils`):

- `neuron_ep` experts run the dense kernels, one local expert per rank.
- TP-only `NKIMoE` experts (Qwen3, DeepSeek-V3 and GPT-OSS) run the routed
  kernels, with block tables built as the bf16 paths build them.
- GPT-OSS experts run the kernels' Swish with the GPT-OSS clamps and their gate/up
  and down biases. They run 1x32 only, at TP1 or TP2. wrapX needs the hidden and
  per-rank intermediate sizes to be multiples of 128, which GPT-OSS's 2880 is not;
  1x32 needs multiples of 32, which the per-rank intermediate at TP4 (720) and TP8
  (360) is not. `MXFP8NKIGroupedExperts` raises a `ValueError` for these shapes.

Its config picks the kernel variant:

- `quant_scheme`: `"1x32"` (default) or `"wrapX"` MXFP8 layout. wrapX needs the
  hidden and per-rank intermediate sizes to be multiples of 128.
- `prequantize_weights` (`neuron_ep` experts): feed the GEMM kernels MXFP8 weights
  quantized in the all-gather before the kernel call. Not supported yet.
- `save_gate_up_proj_act`: save the gate/up activations for the backward. Must
  be on until the backward kernel can recompute them.
- `tuning_path`: a JSON file of kernel tunings, such as per-block-size matmul
  configs (format in `nki_mxfp8_utils.read_tuning`). The converter copies its
  content into the experts' configs, so a config dump reproduces the run. Each
  kernel op logs which tuned block sizes its blocks run, and warns about entries
  no block can use.

SelectiveAC saves the forward op's outputs, so the backward doesn't re-run the
forward kernel.

Apply it to a recipe's model config like any converter:
`NeuronMXFP8GroupedExpertsConverter.Config().build().convert(config.model_spec.model)`.
Run it after `MXFP8LinearConverter` to make both the linears and the experts
MXFP8; the router stays bf16.

The kernels need an nkilib that ships `nkilib.experimental.moe_mxfp8`. At TP4,
Qwen3-30B-A3B and DeepSeek-V3 16B have per-rank intermediate sizes of 192 and
352, which need an nkilib whose 1x32 kernels support multiples of 32.

## Training configuration

These recipes use the bundled `c4_test` dataset, 10 training steps, 10 warmup
steps, and per-step metrics so that a new installation can perform a bounded
smoke run. Before starting a training workload, override the dataset, asset
path, step count, checkpoint, output, and topology settings for the target
environment.
