# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Shared trainer settings for Neuron recipes."""

from dataclasses import replace
from pathlib import Path
from typing import Literal

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer import default_adamw
from torchtitan.components.quantization import MXFP8LinearConverter
from torchtitan.config import CompileConfig, ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from torchtitan_neuron.components.quantization.mx_moe import (
    NeuronMXFP8GroupedExpertsConverter,
)
from torchtitan_neuron.models.common.token_dispatcher import use_neuron_token_dispatcher
from torchtitan_neuron.models.common.varlen import with_host_varlen_metadata


def neuron_compile() -> CompileConfig:
    """Compile settings for Neuron recipes that run under torch.compile."""
    return CompileConfig(
        enable=True,
        components=["model", "loss", "grad_clip"],
        backend="neuron",
    )


def without_compile(config: Trainer.Config) -> Trainer.Config:
    """Run ``config`` eagerly; ``--compile.enable`` restores its compile settings.

    Eager runs cannot keep async TP, which needs the model compiled.
    """
    config.compile = replace(config.compile, enable=False)
    return config


def neuron_tp4_fsdp16_trainer(
    model_spec: ModelSpec,
    *,
    lr: float,
    lr_scheduler: LRSchedulersContainer.Config,
    training: TrainingConfig,
) -> Trainer.Config:
    """Eager TP4 x FSDP16 trainer with selective AC, ``c4_test`` and the in-repo tokenizer."""
    for layer in model_spec.model.layers:
        # Neuron does not support the RoPE gather; use the prefix-cache path.
        layer.attention.rope.use_prefix_cache_for_positions = True
    model_spec.parallelize_fn = with_host_varlen_metadata(model_spec.parallelize_fn)
    return Trainer.Config(
        model_spec=model_spec,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4_test"),
        metrics=MetricsProcessor.Config(log_freq=1),
        optimizer=default_adamw(lr=lr),
        lr_scheduler=lr_scheduler,
        training=training,
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=-1,
            tensor_parallel_degree=4,
        ),
        checkpoint=CheckpointManager.Config(enable=False),
        activation_checkpoint=SelectiveAC.Config(),
        compile=CompileConfig(enable=False, backend="neuron"),
    )


def with_neuron_fused_combine(config: Trainer.Config) -> Trainer.Config:
    """Return ``config`` with ``NeuronTokenDispatcher`` in each MoE layer.

    Its combine runs as one fused NKI kernel.
    """
    if use_neuron_token_dispatcher(config.model_spec.model) == 0:
        raise ValueError("The model has no MoE layer with an AllToAllTokenDispatcher.")
    return config


# Linear FQN patterns the MXFP8 recipes convert. The LM head and embeddings stay bf16.
# Dense models: every in-layer linear (attention and FFN).
MXFP8_LAYER_LINEAR_FQNS = ["layers"]
# MoE models: the attention linears; the router stays bf16 and the routed experts take
# their own converter.
MXFP8_ATTENTION_FQNS = ["attention"]
# DeepSeek-V3 at TP4: attention wq/wkv_b/wo and the shared experts. The dense FFN stays
# bf16: its per-rank K (10944 / 4 = 2736) is not a multiple of 32, which the NKI MXFP8
# matmul requires. wkv_a stays bf16 too.
MXFP8_DEEPSEEK_V3_TP4_FQNS = [
    "attention.wq",
    "attention.wkv_b",
    "attention.wo",
    "shared_experts",
]


def nki_wrapx_backend_options():
    """NKI MXFP8 linear options: wrapX layout, two-GEMM backward."""
    from torchao.prototype.mx_formats.neuron_mxfp8 import (
        NeuronMXFP8BackendOptions,
        NkiKernelOptions,
        QuantScheme,
    )

    return NeuronMXFP8BackendOptions(
        nki=NkiKernelOptions(quant_scheme=QuantScheme.WRAPX)
    )


def mlir_backend_options():
    """MLIR (non-NKI) MXFP8 linear options."""
    from torchao.prototype.mx_formats.neuron_mxfp8 import (
        NeuronLowering,
        NeuronMXFP8BackendOptions,
    )

    return NeuronMXFP8BackendOptions(lowering=NeuronLowering.MLIR)


def linear_backend_options(lowering: Literal["nki", "mlir"]):
    """Backend options of the MXFP8 linears for ``lowering``: ``"nki"`` (wrapX) or
    ``"mlir"``. The experts always run on the NKI kernels."""
    if lowering == "nki":
        return nki_wrapx_backend_options()
    if lowering == "mlir":
        return mlir_backend_options()
    raise ValueError(f"Unknown linear lowering {lowering!r}; use 'nki' or 'mlir'.")


_MXFP8_MOE_TUNINGS = Path(__file__).with_name("mxfp8_moe_tunings")


def mxfp8_moe_tuning(name: str) -> str:
    """Path of the shipped MXFP8 MoE kernel tuning ``mxfp8_moe_tunings/<name>.json``.

    A tuning serves every recipe whose expert kernels see the same shapes and weight
    mode: the file name gives the model, TP degree, block size and quant scheme, with
    ``_prequant`` for pre-quantized expert weights. FSDP2 and SimpleFSDP, eager and
    compile, make the same expert-kernel calls.
    """
    return str(_MXFP8_MOE_TUNINGS / f"{name}.json")


def with_mxfp8(
    config: Trainer.Config,
    fqns: list[str],
    *,
    moe_experts: bool = False,
    moe_tuning: str | None = None,
    linear_lowering: Literal["nki", "mlir"] = "nki",
) -> Trainer.Config:
    """Convert ``fqns`` linears, and with ``moe_experts`` the MoE experts, to MXFP8.

    ``linear_lowering`` picks how the linears lower: ``"nki"`` (wrapX kernels) or
    ``"mlir"``. The experts run on the NKI MXFP8 MoE kernels either way.

    ``moe_tuning`` names the experts' shipped kernel tuning (``mxfp8_moe_tuning``);
    ``None`` leaves the kernels' defaults.
    """
    converters = [
        MXFP8LinearConverter.Config(
            fqns=fqns,
            model_compile_enabled=config.compile.enable
            and "model" in config.compile.components,
            backend_options=linear_backend_options(linear_lowering),
        )
    ]
    if moe_experts:
        converters.append(
            NeuronMXFP8GroupedExpertsConverter.Config(
                quant_scheme="1x32",
                tuning_path=mxfp8_moe_tuning(moe_tuning) if moe_tuning else None,
            )
        )
    for converter in converters:
        config.model_spec.model = converter.build().convert(config.model_spec.model)
    return config
