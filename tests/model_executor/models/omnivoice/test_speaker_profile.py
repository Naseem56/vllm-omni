# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import torch

from vllm_omni.model_executor.models.omnivoice.reference_audio import OmniVoiceEncodedReference
from vllm_omni.model_executor.models.omnivoice.speaker_profile import (
    load_omnivoice_speaker_profile,
    save_omnivoice_speaker_profile,
)


def test_save_and_load_omnivoice_speaker_profile(tmp_path):
    profile_path = tmp_path / "speaker.pt"
    encoded_reference = OmniVoiceEncodedReference(
        ref_audio_tokens=torch.ones((8, 12), dtype=torch.long),
        ref_text="Reference transcript.",
        ref_rms=0.18,
        sample_rate=24000,
        num_samples=48000,
    )

    save_omnivoice_speaker_profile(
        output_path=profile_path,
        name="Speaker_A",
        encoded_reference=encoded_reference,
        speaker_description="Calm narrator",
    )

    profile = load_omnivoice_speaker_profile(profile_path)
    assert profile["name"] == "speaker_a"
    assert profile["ref_text"] == "Reference transcript."
    assert profile["speaker_description"] == "Calm narrator"
    assert profile["embedding_source"] == "speaker_profile"
    assert tuple(profile["ref_audio_tokens"].shape) == (8, 12)
