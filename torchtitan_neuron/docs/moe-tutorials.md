# Training MoE models with torchtitan-neuron

Each MoE model has three kinds of recipe:

- **NKI MoE**, SimpleFSDP + torch.compile: the experts run the NKI blockwise MoE kernels.
- **Stock grouped_mm**, eager or SimpleFSDP + torch.compile: the experts run TorchTitan's own `GroupedExperts` with `torch._grouped_mm`, on the torch-neuronx dynamic kernels. Use this to run upstream TorchTitan MoE code unchanged.
- **Stock grouped_mm with the fused combine**: the stock recipe with `NeuronTokenDispatcher`, which runs the MoE combine (score and scatter-add) as one NKI kernel. Eager only.

Each section below is one recipe variant and shows one or two models. The same recipes exist for Qwen3-30B-A3B, DeepSeek-V3-16B, and GPT-OSS-20B, and the last line of each section names the configs for the other models.

All commands below run on one trn2.48xlarge node: 64 ranks, TP4 x FSDP16, local batch size 4, global batch size 64, and sequence length 4096. The stock grouped_mm recipes set all of these, so their commands need no extra flags.

## Setup

```shell
cd /workspace/torchtitan_neuron
pip install -r requirements.txt
pip install -e .
```

The Qwen3-30B-A3B NKI recipe needs its tokenizer:

```shell
python scripts/download_hf_assets.py --repo_id Qwen/Qwen3-30B-A3B --assets tokenizer
```

The stock grouped_mm recipes use the in-repo test tokenizer, so they need no download.

## NKI MoE, SimpleFSDP + torch.compile

Qwen3-30B-A3B:

```bash
torchrun --nproc_per_node=64 --local-ranks-filter 0 -m torchtitan.train \
  --module torchtitan_neuron.experiments.graph_trainer.qwen3 \
  --config qwen3_30b_a3b_nki_fullac_simplefsdp \
  --parallelism.tensor_parallel_degree=4 \
  --parallelism.enable_async_tensor_parallel \
  --training.local_batch_size=4 \
  --training.global_batch_size=64
```

DeepSeek-V3-16B:

```bash
torchrun --nproc_per_node=64 --local-ranks-filter 0 -m torchtitan.train \
  --module torchtitan_neuron.experiments.graph_trainer.deepseek_v3 \
  --config simple_fsdp_deepseek_v3_16b_nki_tp4_fsdp16
```

GPT-OSS-20B has the same recipe: `--module torchtitan_neuron.experiments.graph_trainer.gpt_oss --config simple_fsdp_gpt_oss_20b_nki_tp4_fsdp16`.

## Stock grouped_mm, eager

Qwen3-30B-A3B:

```bash
torchrun --nproc_per_node=64 --local-ranks-filter 0 -m torchtitan.train \
  --module torchtitan_neuron.models.qwen3 \
  --config qwen3_30b_a3b_stock_gmm_tp4_fsdp16
```

GPT-OSS-20B:

```bash
torchrun --nproc_per_node=64 --local-ranks-filter 0 -m torchtitan.train \
  --module torchtitan_neuron.models.gpt_oss \
  --config gpt_oss_20b_stock_gmm_tp4_fsdp16
```

DeepSeek-V3-16B has the same recipe: `--module torchtitan_neuron.models.deepseek_v3 --config deepseek_v3_16b_stock_gmm_tp4_fsdp16`.

## Stock grouped_mm, SimpleFSDP + torch.compile

GPT-OSS-20B:

```bash
torchrun --nproc_per_node=64 --local-ranks-filter 0 -m torchtitan.train \
  --module torchtitan_neuron.experiments.graph_trainer.gpt_oss \
  --config simple_fsdp_gpt_oss_20b_stock_gmm_tp4_fsdp16
```

Qwen3-30B-A3B:

```bash
torchrun --nproc_per_node=64 --local-ranks-filter 0 -m torchtitan.train \
  --module torchtitan_neuron.experiments.graph_trainer.qwen3 \
  --config qwen3_30b_a3b_stock_gmm_tp4_fsdp16_simplefsdp
```

DeepSeek-V3-16B has the same recipe: `--module torchtitan_neuron.experiments.graph_trainer.deepseek_v3 --config simple_fsdp_deepseek_v3_16b_stock_gmm_tp4_fsdp16`.

## Stock grouped_mm with the fused combine, eager

Qwen3-30B-A3B:

```bash
torchrun --nproc_per_node=64 --local-ranks-filter 0 -m torchtitan.train \
  --module torchtitan_neuron.models.qwen3 \
  --config qwen3_30b_a3b_stock_gmm_fused_combine_tp4_fsdp16
```

The other models have the same recipe: `--module torchtitan_neuron.models.deepseek_v3 --config deepseek_v3_16b_stock_gmm_fused_combine_tp4_fsdp16` and `--module torchtitan_neuron.models.gpt_oss --config gpt_oss_20b_stock_gmm_fused_combine_tp4_fsdp16`.

## What to expect

The first training step compiles the model, so it takes a few minutes. A second run with the same compile cache starts much faster. After step 1, expect consistent throughput.
