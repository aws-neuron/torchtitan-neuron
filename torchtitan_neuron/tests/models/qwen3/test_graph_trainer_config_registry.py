# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

# ruff: noqa: E402

import inspect
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")

from torchtitan.components.optimizer import register_moe_load_balancing_hook
from torchtitan.components.quantization.utils import has_quantization
from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC
from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.experiments.graph_trainer.chunked_loss import (
    ChunkedLossWrapperWithParamGrads,
)
from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
from torchtitan.experiments.graph_trainer.qwen3 import (
    config_registry as core_graph_config_registry,
)
from torchtitan.experiments.graph_trainer.qwen3.parallelize import parallelize_qwen3
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.tools.utils import has_neuron_capability

from torchtitan_neuron.components.quantization import torchao_supports_neuron
from torchtitan_neuron.components.quantization.mx_moe import (
    NeuronMXFP8GroupedExpertsConverter,
)
from torchtitan_neuron.experiments.graph_trainer.qwen3 import (
    config_registry as graph_config_registry,
)
from torchtitan_neuron.models.qwen3 import (
    config_registry as trainer_config_registry,
    nki_moe,
)


def _config_factories():
    factories = []
    for name, factory in inspect.getmembers(
        graph_config_registry,
        inspect.isfunction,
    ):
        if (
            not name.startswith("qwen3_")
            or factory.__module__ != graph_config_registry.__name__
        ):
            continue
        if any(
            parameter.default is inspect.Parameter.empty
            for parameter in inspect.signature(factory).parameters.values()
        ):
            continue
        marks = (
            pytest.mark.skipif(
                not has_neuron_capability("mxfp8"),
                reason="MXFP8 configs require a real Neuron trn3 device",
            )
            if "mxfp8" in name
            else ()
        )
        factories.append(pytest.param(factory, id=name, marks=marks))
    return factories


@pytest.mark.parametrize("config_factory", _config_factories())
def test_graph_trainer_recipes_finalize_model_sharding(config_factory):
    config = config_factory()

    config.model_spec.model.update_from_config(config=config)

    for layer in config.model_spec.model.layers:
        moe = layer.moe
        if isinstance(moe, nki_moe.NKIMoE.Config):
            assert moe.sharding_config is not None
            assert moe.router.gate.sharding_config is not None
            assert moe.experts.sharding_config is not None


def test_neuron_graph_trainer_recipes_are_not_registered_in_core():
    assert not hasattr(
        core_graph_config_registry,
        "graph_trainer_qwen3_235b_scaled",
    )
    assert not hasattr(
        core_graph_config_registry,
        "simple_fsdp_qwen3_32b_tp4_fsdp16_fullac",
    )


def test_relocated_235b_aot_graph_trainer_recipes():
    config = graph_config_registry.graph_trainer_qwen3_235b_scaled()
    assert config.model_spec.name == "qwen3"
    assert isinstance(config.compile, GraphTrainerCompileConfig)
    assert config.compile.enable is True
    assert config.compile.mode == "aot_fx_trace"


@pytest.mark.parametrize(
    ("registry", "name", "async_tp"),
    [
        ("trainer", "qwen3_30b_a3b_nki_fullac_eager", False),
        ("trainer", "qwen3_30b_a3b_nki_fullac_compile", True),
        ("graph", "qwen3_30b_a3b_nki_fullac_simplefsdp", True),
    ],
)
def test_qwen3_30b_bf16_recipes_are_the_pipeline_setup(registry, name, async_tp):
    """TP4 x FSDP16 on one trn3 node at local batch 4 (global batch 64): the setup the
    bf16 pipeline entries run and their MXFP8 siblings keep, with async TP wherever the
    model is compiled."""
    module = trainer_config_registry if registry == "trainer" else graph_config_registry
    config = getattr(module, name)()
    assert config.parallelism.tensor_parallel_degree == 4
    assert config.parallelism.enable_async_tensor_parallel is async_tp
    assert config.training.local_batch_size == 4
    parallel_dims = ParallelDims.from_config(config.parallelism, world_size=64)
    assert parallel_dims.dp_shard == 16
    assert config.training.local_batch_size * parallel_dims.dp_shard == 64


def test_qwen3_30b_simple_fsdp_recipe_reuses_trainer_model():
    base = trainer_config_registry.qwen3_30b_a3b_nki_fullac_eager()
    config = graph_config_registry.qwen3_30b_a3b_nki_fullac_simplefsdp()

    assert config.model_spec.flavor == base.model_spec.flavor
    assert len(config.model_spec.model.layers) == 48
    assert config.training.local_batch_size == base.training.local_batch_size
    assert config.training.steps == base.training.steps
    assert config.dataloader.dataset == base.dataloader.dataset
    assert config.model_spec.name == "simple_fsdp/qwen3"
    assert isinstance(config.compile, GraphTrainerCompileConfig)
    assert config.compile.enable is True
    assert config.compile.mode == "jit"
    assert config.compile.components == ["model", "loss", "grad_clip"]
    assert config.model_spec.parallelize_fn is parallelize_qwen3
    assert config.model_spec.post_optimizer_build_fn is register_moe_load_balancing_hook
    assert config.override.imports == []
    # JIT mode keeps the Trainer loss wrapper. The param-grad wrapper delays the
    # first backward compile.
    assert type(config.loss) is type(base.loss)
    assert not isinstance(config.loss, ChunkedLossWrapperWithParamGrads.Config)


def test_qwen3_235b_six_layer_4k_neuron_ep_recipes():
    trainer = (
        trainer_config_registry.qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile()
    )
    graph = (
        graph_config_registry.qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile_simplefsdp()
    )

    for config in (trainer, graph):
        assert len(config.model_spec.model.layers) == 6
        assert config.training.seq_len == 4096
        assert isinstance(config.activation_checkpoint, SelectiveAC.Config)
        assert config.parallelism.expert_parallel_degree == 64
        assert config.parallelism.tensor_parallel_degree == 4
        assert config.compile.enable is True
        assert config.compile.backend == "neuron"
        assert config.compile.components == ["model", "loss"]
        for layer in config.model_spec.model.layers:
            assert layer.moe.num_experts == 64
            assert layer.moe.router.top_k == 8
            assert isinstance(layer.moe.experts, nki_moe.BWMMGroupedExperts.Config)

    assert graph.model_spec.name == "simple_fsdp/qwen3"


@pytest.mark.parametrize("tuned", [False, True])
def test_mxfp8_experts_converter_sets_the_kernel_config(tmp_path, tuned):
    mx = pytest.importorskip("torchtitan_neuron.models.common.nki_moe_mxfp8")
    mx_utils = pytest.importorskip("torchtitan_neuron.models.common.nki_mxfp8_utils")
    config = (
        trainer_config_registry.qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile()
    )
    tuning_path = None
    if tuned:
        spec = {
            "forward": {"reuse_spilled_weights": False},
            "backward": {"pe_transpose_only": True},
        }
        tuning_path = str(tmp_path / "tuning.json")
        (tmp_path / "tuning.json").write_text(json.dumps(spec))

    model = (
        NeuronMXFP8GroupedExpertsConverter.Config(
            quant_scheme="wrapX", tuning_path=tuning_path
        )
        .build()
        .convert(config.model_spec.model)
    )

    tuning = mx_utils.read_tuning(tuning_path, "wrapX") if tuned else None
    for layer in model.layers:
        assert type(layer.moe.experts) is mx.MXFP8BWMMGroupedExperts.Config
        assert layer.moe.experts.quant_scheme == "wrapX"
        # The experts' config carries the file's content, not its path.
        assert layer.moe.experts.tuning == tuning


def test_mxfp8_experts_converter_rejects_experts_without_an_mxfp8_kernel():
    pytest.importorskip("torchtitan_neuron.models.common.nki_moe_mxfp8")
    config = (
        trainer_config_registry.qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile()
    )
    model = config.model_spec.model
    model.layers[0].moe.experts = GroupedExperts.Config(
        dim=8,
        hidden_dim=16,
        num_experts=1,
        token_dispatcher=model.layers[0].moe.experts.token_dispatcher,
    )

    with pytest.raises(ValueError, match="no MXFP8 MoE kernel for GroupedExperts"):
        NeuronMXFP8GroupedExpertsConverter.Config().build().convert(model)


def test_qwen3_235b_ep128_4k_neuron_ep_recipes():
    trainer = (
        trainer_config_registry.qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile()
    )
    graph = (
        graph_config_registry.qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile_simplefsdp()
    )

    for config in (trainer, graph):
        assert len(config.model_spec.model.layers) == 6
        assert config.training.seq_len == 4096
        assert isinstance(config.activation_checkpoint, SelectiveAC.Config)
        assert config.parallelism.expert_parallel_degree == 128
        assert config.parallelism.tensor_parallel_degree == 4
        for layer in config.model_spec.model.layers:
            assert layer.moe.num_experts == 128
            assert layer.moe.router.top_k == 8
            assert isinstance(layer.moe.experts, nki_moe.BWMMGroupedExperts.Config)


def test_qwen3_235b_ep64_nle2_4k_neuron_ep_recipe():
    config = (
        trainer_config_registry.qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile()
    )

    assert len(config.model_spec.model.layers) == 6
    assert config.training.seq_len == 4096
    assert isinstance(config.activation_checkpoint, SelectiveAC.Config)
    assert config.parallelism.expert_parallel_degree == 64
    assert config.parallelism.tensor_parallel_degree == 4
    for layer in config.model_spec.model.layers:
        assert layer.moe.num_experts == 128
        assert layer.moe.router.top_k == 8
        assert isinstance(layer.moe.experts, nki_moe.BWMMGroupedExperts.Config)


@pytest.mark.parametrize(
    ("config_factory", "ep", "expert_fsdp"),
    [
        pytest.param(
            trainer_config_registry.qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile,
            128,
            2,
            id="ep128_fsdp2",
        ),
        pytest.param(
            lambda: graph_config_registry._to_qwen3_neuron_graph_trainer_config(
                trainer_config_registry.qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile()
            ),
            128,
            2,
            id="ep128_simplefsdp",
        ),
    ],
)
def test_qwen3_235b_94layer_fsdp64_pp1_topology(config_factory, ep, expert_fsdp):
    config = config_factory()

    assert len(config.model_spec.model.layers) == 94
    assert config.training.seq_len == 4096
    assert config.training.local_batch_size == 1
    assert isinstance(config.activation_checkpoint, FullAC.Config)
    for layer in config.model_spec.model.layers:
        assert layer.moe.num_experts == 128
        assert isinstance(layer.moe.experts, nki_moe.BWMMGroupedExperts.Config)

    parallel_dims = ParallelDims.from_config(config.parallelism, world_size=256)
    assert parallel_dims.pp == 1
    assert parallel_dims.dp_replicate == 1
    assert parallel_dims.dp_shard == 64
    assert parallel_dims.tp == 4
    assert parallel_dims.ep == ep
    assert (
        parallel_dims.dp_shard * parallel_dims.cp * parallel_dims.tp // parallel_dims.ep
        == expert_fsdp
    )


def test_qwen3_235b_ep128_pp2_preserves_pipeline_configuration():
    trainer = (
        trainer_config_registry.qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile()
    )
    graph = (
        graph_config_registry.qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile_simplefsdp()
    )

    for config in (trainer, graph):
        assert config.parallelism.expert_parallel_degree == 128
        assert config.parallelism.tensor_parallel_degree == 4
        assert config.parallelism.pipeline_parallel_degree == 2
        assert config.parallelism.pipeline_parallel_schedule == "1F1B"
        assert config.parallelism.pipeline_parallel_first_stage_less_layers == 0
        assert config.parallelism.pipeline_parallel_last_stage_less_layers == 0
        assert config.training.local_batch_size == 16

    assert graph.model_spec.name == "simple_fsdp/qwen3"
    assert graph.model_spec.pipelining_fn is not None


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"),
    reason="requires a real Neuron trn3 device (converter build gates on mxfp8)",
)
def test_simple_fsdp_qwen3_32b_mxfp8_fused_configs():
    """The ..._wrapx and ..._mlir recipes name the core MXFP8LinearConverter; on trn3 it
    delegates to the Neuron fused path (Linear -> NeuronMXFP8FusedLinear)."""
    from torchao.prototype.mx_formats.neuron_mxfp8 import NeuronLowering, QuantScheme
    from torchtitan.components.quantization.utils import has_quantization
    from torchtitan.models.common.nn_modules import Linear

    from torchtitan_neuron.components.quantization import NeuronMXFP8FusedLinear

    def _fused_linear_configs(cfg):
        model = cfg.model_spec.model
        return [
            c
            for _fqn, c, _parent, _attr in model.traverse(Linear.Config)
            if isinstance(c, NeuronMXFP8FusedLinear.Config)
        ]

    # wrapX layout opt-in.
    wrapx = graph_config_registry.simple_fsdp_qwen3_32b_tp4_fsdp16_sac_mxfp8_wrapx()
    opts = _fused_linear_configs(wrapx)[0].backend_options
    assert (
        opts.lowering is NeuronLowering.NKI
        and opts.nki.quant_scheme is QuantScheme.WRAPX
    )
    assert has_quantization(wrapx.model_spec.model)

    # MLIR lowering opt-in.
    mlir = graph_config_registry.simple_fsdp_qwen3_32b_tp4_fsdp16_sac_mxfp8_mlir()
    opts = _fused_linear_configs(mlir)[0].backend_options
    assert opts.lowering is NeuronLowering.MLIR
    assert has_quantization(mlir.model_spec.model)


@pytest.mark.skipif(
    not torchao_supports_neuron(), reason="requires torchao with Neuron MXFP8 support"
)
def test_only_prequant_mxfp8_recipes_opt_in_to_the_fused_backward(monkeypatch):
    """Converter configs are captured before the build, which needs trn3."""
    captured = {}

    def capture(*_args, converters=None, **kwargs):
        captured.update(kwargs, converters=converters)
        return SimpleNamespace()

    monkeypatch.setattr(
        graph_config_registry, "_neuron_qwen3_simple_fsdp_config", capture
    )
    names = [
        n
        for n, _ in inspect.getmembers(graph_config_registry, inspect.isfunction)
        if n.startswith("simple_fsdp_") and "_mxfp8" in n
    ]
    # An ``_mxfp8`` recipe with a ``_wprequant`` sibling ships pre-quantized too.
    prequant = [
        n for n in names if n.endswith("_wprequant") or f"{n}_wprequant" in names
    ]
    assert "simple_fsdp_qwen3_32b_tp4_fsdp16_sac_mxfp8_wprequant" in prequant
    for name in names:
        getattr(graph_config_registry, name)()
        (conv,) = captured["converters"]
        if name in prequant:
            assert conv.prequantize_weights, name
            assert conv.backend_options.nki.fused_backward is True, name
        else:
            assert not conv.prequantize_weights, name
            opts = conv.backend_options
            assert opts is None or not opts.nki.fused_backward, name
    graph_config_registry.simple_fsdp_qwen3_4b_tp4_fsdp16_sac_mxfp8_wprequant()
    batch = (captured["local_batch_size"], captured["global_batch_size"])
    assert batch == (2, 32)


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"),
    reason="requires a real Neuron trn3 device (the linear converter build gates on it)",
)
@pytest.mark.parametrize(
    "name",
    [
        "qwen3_30b_a3b_nki_fullac_simplefsdp_mxfp8",
        "qwen3_30b_a3b_nki_fullac_simplefsdp_mxfp8_wprequant",
    ],
)
def test_qwen3_30b_mxfp8_recipes_prequantize_linears_and_experts(name):
    """``prequantize_weights`` has to reach both groups: the experts' config field and
    the linears' ``quantize_before_gather``."""
    mx = pytest.importorskip("torchtitan_neuron.models.qwen3.nki_moe_mxfp8")

    config = getattr(graph_config_registry, name)()
    assert config.parallelism.tensor_parallel_degree == 4
    assert config.parallelism.enable_async_tensor_parallel is True
    assert config.training.local_batch_size == 4
    for layer in config.model_spec.model.layers:
        experts = layer.moe.experts
        assert type(experts) is mx.MXFP8NKIGroupedExperts.Config
        assert experts.quant_scheme == "1x32"
        assert experts.prequantize_weights is True
        # Every layer is MoE, so the attention linears are the only ones matched.
        for linear in (layer.attention.qkv_linear.wqkv, layer.attention.wo):
            assert has_quantization(linear)
            assert linear.quantize_before_gather is True
            assert linear.fused_backward is False
        assert not has_quantization(layer.moe.router.gate)


@pytest.mark.parametrize(
    "base",
    [
        "qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile_simplefsdp",
        "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile_simplefsdp",
        "qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile_simplefsdp",
        "qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile_simplefsdp",
        "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_pp2_compile_simplefsdp",
        "qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile_simplefsdp",
    ],
)
def test_qwen3_235b_mxfp8_wprequant_prequantizes_only_the_linears(base, monkeypatch):
    """The neuron_ep experts have no pre-quantized path, so only the linears opt in,
    and ``_mxfp8`` ships that pre-quantized sibling. Converter configs are captured
    before the build, which needs trn3."""
    from torchtitan.components.quantization import MXFP8LinearConverter

    captured = []

    def capture(converter):
        captured.append(converter)
        return SimpleNamespace(convert=lambda model: model)

    monkeypatch.setattr(MXFP8LinearConverter.Config, "build", capture)
    monkeypatch.setattr(NeuronMXFP8GroupedExpertsConverter.Config, "build", capture)
    for suffix in ("_mxfp8", "_mxfp8_wprequant"):
        captured.clear()
        getattr(graph_config_registry, base + suffix)()
        linear, experts = captured
        assert linear.prequantize_weights is True, suffix
        assert experts.prequantize_weights is False, suffix


@pytest.mark.parametrize(
    ("registry", "name", "async_tp", "prequantized"),
    [
        ("trainer", "qwen3_30b_a3b_nki_tp2_fsdp32_sac_eager_mxfp8", False, False),
        ("trainer", "qwen3_30b_a3b_nki_tp2_fsdp32_sac_compile_mxfp8", True, False),
        ("graph", "qwen3_30b_a3b_nki_tp2_fsdp32_sac_simplefsdp_mxfp8", True, True),
        (
            "graph",
            "qwen3_30b_a3b_nki_tp2_fsdp32_sac_simplefsdp_mxfp8_wprequant",
            True,
            True,
        ),
    ],
)
def test_qwen3_30b_tp2_mxfp8_recipes_take_the_tp2_speed_settings(
    registry, name, async_tp, prequantized, monkeypatch
):
    """TP2 x FSDP32, SelectiveAC, local batch 2 (global 64 on one node); only the
    SimpleFSDP ones pre-quantize. Converter configs are captured before the build,
    which needs trn3; the wrapX options need the Neuron torchao fork, so they are
    stubbed."""
    from torchtitan.components.quantization import MXFP8LinearConverter

    from torchtitan_neuron.experiments.graph_trainer import configs as graph_configs
    from torchtitan_neuron.models.common import recipes

    captured = []

    def capture(converter):
        captured.append(converter)
        return SimpleNamespace(convert=lambda model: model)

    monkeypatch.setattr(MXFP8LinearConverter.Config, "build", capture)
    monkeypatch.setattr(NeuronMXFP8GroupedExpertsConverter.Config, "build", capture)
    for module in (recipes, graph_configs):
        monkeypatch.setattr(module, "nki_wrapx_backend_options", lambda: None)
    module = trainer_config_registry if registry == "trainer" else graph_config_registry
    config = getattr(module, name)()

    assert isinstance(config.activation_checkpoint, SelectiveAC.Config)
    assert config.training.local_batch_size == 2
    assert config.parallelism.enable_async_tensor_parallel is async_tp
    parallel_dims = ParallelDims.from_config(config.parallelism, world_size=64)
    assert (parallel_dims.tp, parallel_dims.dp_shard, parallel_dims.ep) == (2, 32, 1)
    gbs = config.training.global_batch_size
    assert (gbs if gbs > 0 else parallel_dims.dp_shard * 2) == 64
    linear, experts = captured
    assert bool(linear.prequantize_weights) is prequantized
    assert bool(experts.prequantize_weights) is prequantized
