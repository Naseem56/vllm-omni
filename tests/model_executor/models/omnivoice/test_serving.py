# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import torch

from vllm_omni.model_executor.models.omnivoice.serving import build_omnivoice_diffusion_prompt


async def _unused_resolve_ref_audio(_: str):
    raise AssertionError("resolve_ref_audio should not be called for named speaker profiles")


def _unused_validate_ref_audio_format(_: str):
    raise AssertionError("validate_ref_audio_format should not be called for named speaker profiles")


async def test_build_omnivoice_diffusion_prompt_uses_named_profile():
    class Request:
        input = "Hello there"
        task_type = None
        language = "English"
        instructions = None
        ref_text = None
        ref_audio = None
        voice = "Alice"

    prompt = await build_omnivoice_diffusion_prompt(
        Request(),
        resolve_ref_audio=_unused_resolve_ref_audio,
        validate_ref_audio_format=_unused_validate_ref_audio_format,
        speaker_profiles={
            "alice": {
                "name": "alice",
                "ref_audio_tokens": torch.ones((8, 10), dtype=torch.long),
                "ref_text": "Reference transcript.",
                "ref_rms": 0.12,
                "speaker_description": "Warm narrator",
            }
        },
    )

    assert prompt["task_type"] == "Base"
    assert prompt["ref_text"] == "Reference transcript."
    assert prompt["speaker_description"] == "Warm narrator"
    assert tuple(prompt["ref_audio_tokens"].shape) == (8, 10)


async def test_build_omnivoice_diffusion_prompt_default_voice_keeps_auto_mode():
    class Request:
        input = "Hello there"
        task_type = None
        language = None
        instructions = None
        ref_text = None
        ref_audio = None
        voice = "default"

    prompt = await build_omnivoice_diffusion_prompt(
        Request(),
        resolve_ref_audio=_unused_resolve_ref_audio,
        validate_ref_audio_format=_unused_validate_ref_audio_format,
        speaker_profiles={"alice": {"name": "alice"}},
    )

    assert prompt == {"input": "Hello there"}
