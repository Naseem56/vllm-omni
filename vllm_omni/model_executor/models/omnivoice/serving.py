# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OmniVoice serving helpers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from vllm_omni.model_executor.models.omnivoice.speaker_profile import normalize_omnivoice_speaker_name

_OMNIVOICE_AUTO_VOICE_ALIASES = {"", "auto", "default"}


def _normalize_optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


async def build_omnivoice_diffusion_prompt(
    request: Any,
    *,
    resolve_ref_audio: Callable[[str], Awaitable[tuple[list[float], int]]],
    validate_ref_audio_format: Callable[[str], str | None],
    speaker_profiles: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an OmniVoice diffusion prompt from an OpenAI speech request."""
    input_text = _normalize_optional_text(getattr(request, "input", None))
    if input_text is None:
        raise ValueError("Input text cannot be empty")

    prompt: dict[str, Any] = {
        "input": input_text,
    }

    task_type = _normalize_optional_text(getattr(request, "task_type", None))
    if task_type is not None:
        prompt["task_type"] = task_type

    language = _normalize_optional_text(getattr(request, "language", None))
    if language is not None:
        prompt["language"] = language

    instructions = _normalize_optional_text(getattr(request, "instructions", None))
    if instructions is not None:
        prompt["instructions"] = instructions

    ref_text = _normalize_optional_text(getattr(request, "ref_text", None))
    voice = _normalize_optional_text(getattr(request, "voice", None))
    selected_profile: dict[str, Any] | None = None
    if voice is not None:
        voice_name = normalize_omnivoice_speaker_name(voice)
        if voice_name not in _OMNIVOICE_AUTO_VOICE_ALIASES:
            if speaker_profiles and voice_name in speaker_profiles:
                selected_profile = speaker_profiles[voice_name]
            else:
                supported = ", ".join(sorted(speaker_profiles)) if speaker_profiles else ""
                if supported:
                    raise ValueError(f"Invalid OmniVoice voice '{voice}'. Supported: {supported}")
                raise ValueError(
                    f"Invalid OmniVoice voice '{voice}'. No persisted OmniVoice speaker profiles are configured."
                )

    ref_audio = getattr(request, "ref_audio", None)
    if selected_profile is not None:
        if ref_audio is not None:
            raise ValueError("OmniVoice named speaker profiles cannot be combined with 'ref_audio'")
        if ref_text is not None:
            raise ValueError("OmniVoice named speaker profiles cannot be combined with explicit 'ref_text'")
        task_type = prompt.get("task_type")
        if task_type is not None and task_type != "Base":
            raise ValueError("OmniVoice named speaker profiles require task_type='Base' or omitted task_type")
        prompt["task_type"] = "Base"
        prompt["ref_audio_tokens"] = selected_profile["ref_audio_tokens"]
        prompt["ref_text"] = selected_profile["ref_text"]
        ref_rms = selected_profile.get("ref_rms")
        if ref_rms is not None:
            prompt["ref_rms"] = float(ref_rms)
        speaker_description = _normalize_optional_text(selected_profile.get("speaker_description"))
        if speaker_description is not None:
            prompt["speaker_description"] = speaker_description
        return prompt

    if ref_text is not None:
        prompt["ref_text"] = ref_text

    if ref_audio is not None:
        fmt_err = validate_ref_audio_format(ref_audio)
        if fmt_err is not None:
            raise ValueError(fmt_err)
        wav_list, sr = await resolve_ref_audio(ref_audio)
        prompt["multi_modal_data"] = {"audio": [wav_list, sr]}

    return prompt
