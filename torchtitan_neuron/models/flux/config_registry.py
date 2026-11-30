# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Neuron Flux trainer configs."""

from torchtitan.models.flux.config_registry import flux_dev
from torchtitan.models.flux.trainer import FluxTrainer

# In-repo encoder configs and tokenizer, as in the upstream Flux integration tests.
_TEST_ENCODERS = "tests/assets/flux_test_encoders"
_TEST_TOKENIZER = "tests/assets/tokenizer"


def flux_dev_random_encoders() -> FluxTrainer.Config:
    """FLUX.1-dev (12B transformer) training on cc12m-wds, without the gated FLUX.1-dev weights.

    The T5 and CLIP text encoders and the autoencoder are randomly initialized (the
    encoders from the in-repo configs) and the tokenizers are the in-repo test
    tokenizers, so the run needs no Hugging Face token. The flux_dev transformer,
    optimizer, cc12m-wds data (streamed from Hugging Face) and FullAC are unchanged.

    Local batch 4 per rank: on one trn2.48xlarge node (64 ranks, LNC2, FSDP64) that
    peaks at about 19.4 GiB of the 24 GiB per rank.
    """
    config = flux_dev()
    config.tokenizer.test_mode = True
    config.tokenizer.t5_tokenizer_path = _TEST_TOKENIZER
    config.tokenizer.clip_tokenizer_path = _TEST_TOKENIZER
    config.encoder.random_init = True
    config.encoder.t5_encoder = f"{_TEST_ENCODERS}/t5-v1_1-xxl/"
    config.encoder.clip_encoder = f"{_TEST_ENCODERS}/clip-vit-large-patch14/"
    config.training.local_batch_size = 4
    config.metrics.log_freq = 1
    return config
