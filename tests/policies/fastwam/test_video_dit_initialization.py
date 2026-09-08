#!/usr/bin/env python

# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
from torch import nn

from lerobot.policies.fastwam.wan import model as wan_model
from lerobot.policies.fastwam.wan.model import WanModel
from lerobot.policies.fastwam.wan.video_dit import FastWAMAttentionBlock, WanVideoDiT


@pytest.fixture
def video_config():
    return {
        "hidden_dim": 16,
        "in_dim": 4,
        "ffn_dim": 32,
        "out_dim": 4,
        "text_dim": 8,
        "freq_dim": 8,
        "eps": 1e-6,
        "patch_size": (1, 2, 2),
        "num_heads": 2,
        "attn_head_dim": 8,
        "num_layers": 2,
        "seperated_timestep": True,
    }


def test_fastwam_does_not_construct_discarded_wan_blocks(monkeypatch, video_config):
    def unexpected_block(*args, **kwargs):
        pytest.fail("FastWAM must not allocate temporary WanAttentionBlock instances")

    monkeypatch.setattr(wan_model, "WanAttentionBlock", unexpected_block)
    model = WanVideoDiT(**video_config, fp32_attention=False)
    assert len(model.blocks) == video_config["num_layers"]
    assert all(isinstance(block, FastWAMAttentionBlock) for block in model.blocks)
    assert all(not block.fp32_attention for block in model.blocks)
    assert model.blocks[0] is not model.blocks[1]


def test_fastwam_initializes_final_weights_once(monkeypatch, video_config):
    initialized = []
    original = WanModel.init_weights

    def initialize(self):
        initialized.append(tuple(type(block) for block in self.blocks))
        original(self)

    monkeypatch.setattr(WanModel, "init_weights", initialize)
    WanVideoDiT(**video_config)
    assert initialized == [(FastWAMAttentionBlock,) * video_config["num_layers"]]


def test_wan_default_blocks_are_unchanged():
    model = WanModel(dim=16, ffn_dim=32, num_heads=2, num_layers=2, freq_dim=8, text_dim=8)
    assert all(type(block) is wan_model.WanAttentionBlock for block in model.blocks)


@pytest.mark.parametrize("fp32_attention", [False, True])
def test_legacy_checkpoint_and_forward_are_preserved(monkeypatch, video_config, fp32_attention):
    original_init = WanModel.__init__

    def legacy_init(self, *args, **kwargs):
        # Reproduce the old allocate-then-replace sequence at tiny dimensions.
        factory = kwargs.pop("block_factory")
        original_init(self, *args, **kwargs)
        self.blocks = nn.ModuleList(factory() for _ in range(kwargs["num_layers"]))
        self.init_weights()

    with monkeypatch.context() as context:
        context.setattr(WanModel, "__init__", legacy_init)
        legacy = WanVideoDiT(**video_config, fp32_attention=fp32_attention).eval()

    # A zero-initialized output head would hide differences in the backbone.
    with torch.no_grad():
        legacy.head.head.weight.normal_(std=0.02)
    updated = WanVideoDiT(**video_config, fp32_attention=fp32_attention).eval()
    result = updated.load_state_dict(legacy.state_dict(), strict=True)
    assert not result.missing_keys
    assert not result.unexpected_keys
    torch.testing.assert_close(updated.freqs, legacy.freqs)
    inputs = {
        "x": torch.randn(1, 4, 2, 4, 4),
        "timestep": torch.tensor([1.0]),
        "context": torch.randn(1, 3, 8),
        "context_mask": torch.ones(1, 3, dtype=torch.bool),
        "fuse_vae_embedding_in_latents": True,
    }
    with torch.no_grad():
        expected = legacy(**inputs)
        actual = updated(**inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fastwam_training_backward_remains_valid(video_config):
    model = WanVideoDiT(**video_config)
    output = model(
        x=torch.randn(1, 4, 2, 4, 4),
        timestep=torch.tensor([1.0]),
        context=torch.randn(1, 3, 8),
        fuse_vae_embedding_in_latents=True,
    )
    (output - 1).square().mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
