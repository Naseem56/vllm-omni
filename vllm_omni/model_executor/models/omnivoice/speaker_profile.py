# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utilities for persisted OmniVoice speaker profiles."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from vllm_omni.model_executor.models.omnivoice.reference_audio import OmniVoiceEncodedReference

OMNIVOICE_SPEAKER_PROFILE_FORMAT = "omnivoice_speaker_profile_v1"


def normalize_omnivoice_speaker_name(name: str) -> str:
    normalized = str(name).strip().lower()
    if not normalized:
        raise ValueError("Speaker profile name cannot be empty")
    return normalized


def build_omnivoice_speaker_profile_payload(
    *,
    name: str,
    encoded_reference: OmniVoiceEncodedReference,
    speaker_description: str | None = None,
) -> dict[str, Any]:
    speaker_name = normalize_omnivoice_speaker_name(name)
    description = str(speaker_description).strip() if speaker_description is not None else ""
    payload: dict[str, Any] = {
        "format": OMNIVOICE_SPEAKER_PROFILE_FORMAT,
        "name": speaker_name,
        "ref_audio_tokens": encoded_reference.ref_audio_tokens.detach().cpu().to(dtype=torch.long),
        "ref_text": encoded_reference.ref_text,
        "ref_rms": float(encoded_reference.ref_rms),
        "sample_rate": int(encoded_reference.sample_rate),
        "num_samples": int(encoded_reference.num_samples),
        "created_at": int(time.time()),
    }
    if description:
        payload["speaker_description"] = description
    return payload


def validate_omnivoice_speaker_profile_payload(
    payload: Any,
    *,
    default_name: str | None = None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Speaker profile payload must be a dictionary")
    profile_format = payload.get("format")
    if profile_format not in (None, OMNIVOICE_SPEAKER_PROFILE_FORMAT):
        raise ValueError("Unsupported OmniVoice speaker profile format")

    speaker_name = normalize_omnivoice_speaker_name(payload.get("name", default_name or ""))
    ref_text = str(payload.get("ref_text", "")).strip()
    if not ref_text:
        raise ValueError("Speaker profile is missing non-empty 'ref_text'")

    ref_audio_tokens = None
    for key in ("ref_audio_tokens", "ref_audio_codes", "ref_codes", "reference_codes"):
        if key in payload:
            ref_audio_tokens = payload[key]
            break
    if not isinstance(ref_audio_tokens, torch.Tensor):
        raise ValueError("Speaker profile is missing tensor 'ref_audio_tokens'")
    if ref_audio_tokens.dim() != 2:
        raise ValueError("'ref_audio_tokens' must be a 2D tensor shaped [num_codebooks, num_frames]")

    profile: dict[str, Any] = {
        "format": OMNIVOICE_SPEAKER_PROFILE_FORMAT,
        "name": speaker_name,
        "ref_audio_tokens": ref_audio_tokens.detach().cpu().to(dtype=torch.long),
        "ref_text": ref_text,
        "ref_rms": float(payload.get("ref_rms", 0.0) or 0.0),
        "sample_rate": int(payload.get("sample_rate", 0) or 0),
        "num_samples": int(payload.get("num_samples", 0) or 0),
        "created_at": int(payload.get("created_at", 0) or 0),
        "file_size": int(payload.get("file_size", 0) or 0),
        "mime_type": "application/x-pytorch",
        "embedding_source": "speaker_profile",
        "embedding_dim": None,
    }

    description = str(payload.get("speaker_description", "")).strip()
    if description:
        profile["speaker_description"] = description
    return profile


def load_omnivoice_speaker_profile(path: str | Path) -> dict[str, Any]:
    profile_path = Path(path)
    payload = torch.load(profile_path, map_location="cpu")
    profile = validate_omnivoice_speaker_profile_payload(payload, default_name=profile_path.stem)
    profile["file_size"] = profile_path.stat().st_size
    profile["file_path"] = str(profile_path)
    return profile


def save_omnivoice_speaker_profile(
    *,
    output_path: str | Path,
    name: str,
    encoded_reference: OmniVoiceEncodedReference,
    speaker_description: str | None = None,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_omnivoice_speaker_profile_payload(
        name=name,
        encoded_reference=encoded_reference,
        speaker_description=speaker_description,
    )
    torch.save(payload, path)
    return path
