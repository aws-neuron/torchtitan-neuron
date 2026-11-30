# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

import os

import pytest

# Skip FLUX test when transformers not installed
pytest.importorskip("transformers")

from torchtitan.models.flux.config_registry import flux_dev

from torchtitan_neuron.models.flux.config_registry import flux_dev_random_encoders

_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
)


def test_flux_dev_random_encoders_keeps_flux_dev_training():
    config = flux_dev_random_encoders()
    base = flux_dev()

    assert config.model_spec.name == "flux"
    assert config.model_spec.flavor == base.model_spec.flavor == "flux-dev"
    assert config.dataloader.dataset == base.dataloader.dataset == "cc12m-wds"
    for field in ("optimizer", "lr_scheduler", "activation_checkpoint", "parallelism"):
        assert getattr(config, field) == getattr(base, field)
    assert config.training.local_batch_size == 4
    assert config.training.steps == base.training.steps


def test_flux_dev_random_encoders_needs_no_gated_weights():
    config = flux_dev_random_encoders()

    assert config.encoder.random_init is True
    assert config.tokenizer.test_mode is True
    for path in (
        config.encoder.t5_encoder,
        config.encoder.clip_encoder,
        config.tokenizer.t5_tokenizer_path,
        config.tokenizer.clip_tokenizer_path,
    ):
        assert os.path.isdir(os.path.join(_REPO_ROOT, path)), path
    for path in (config.encoder.t5_encoder, config.encoder.clip_encoder):
        assert os.path.isfile(os.path.join(_REPO_ROOT, path, "config.json")), path
