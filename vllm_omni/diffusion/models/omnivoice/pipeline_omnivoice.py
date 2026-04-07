# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
OmniVoice TTS Pipeline for vLLM-Omni diffusion engine.

Single-stage pipeline that runs the full text-to-speech flow:
  text → tokenize → 32-step iterative unmasking → 8-codebook tokens → DAC decode → 24kHz audio

Uses request-mode execution (all steps in one forward() call).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from typing import ClassVar

import torch
from tokenizers import Tokenizer as HFTokenizer
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.interface import SupportAudioOutput
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.model_executor.models.omnivoice.config import OmniVoiceConfig
from vllm_omni.model_executor.models.omnivoice.duration import RuleDurationEstimator
from vllm_omni.model_executor.models.omnivoice.omnivoice_decoder import OmniVoiceDecoder
from vllm_omni.model_executor.models.omnivoice.omnivoice_generator import OmniVoiceGenerator
from vllm_omni.model_executor.models.omnivoice.reference_audio import OmniVoiceReferenceAudioEncoder

logger = init_logger(__name__)

_EMOTION_TAGS = (
    r"sigh|confirmation-en|question-en|question-ah|question-oh|"
    r"question-ei|question-yi|surprise-ah|surprise-oh|surprise-wa|"
    r"surprise-yo|dissatisfaction-hnn"
)


def _normalize_optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _combine_text(text: str, ref_text: str | None = None) -> str:
    if ref_text:
        full_text = ref_text.strip() + " " + text.strip()
    else:
        full_text = text.strip()

    full_text = re.sub(r"[ \t]*\r?\n[\s]*", ".", full_text)

    chinese_range = r"[\u4e00-\u9fff]"
    pattern = rf"(?<={chinese_range})\s+|\s+(?={chinese_range})"
    full_text = re.sub(pattern, "", full_text)
    full_text = re.sub(rf"\s+(\[({_EMOTION_TAGS})\])", r"\1", full_text)
    return full_text


def get_omnivoice_post_process_func(od_config: OmniDiffusionConfig):
    """Post-processing: convert audio tensor to numpy for WAV encoding."""

    def post_process_func(audio: torch.Tensor, output_type: str = "np"):
        if output_type == "pt":
            return audio
        return audio.cpu().float().numpy()

    return post_process_func


class OmniVoicePipeline(nn.Module, SupportAudioOutput):
    """OmniVoice text-to-speech pipeline for the diffusion engine.

    Wraps OmniVoiceGenerator (32-step iterative unmasking) and
    OmniVoiceDecoder (HiggsAudioV2 RVQ + DAC) into a single forward() call.
    """

    support_audio_output: ClassVar[bool] = True

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        self.device = get_local_device()
        self.model_path = od_config.model

        # Resolve model path (HF hub ID → local cache)
        if not os.path.isdir(self.model_path):
            from huggingface_hub import snapshot_download

            self.model_path = snapshot_download(self.model_path)

        # Load OmniVoice config
        config_path = os.path.join(self.model_path, "config.json")
        with open(config_path) as f:
            hf_config = json.load(f)
        self.config = OmniVoiceConfig(**hf_config)

        # Build generator and decoder
        self.generator = OmniVoiceGenerator(self.config)
        self.decoder = OmniVoiceDecoder(self.config)

        # Tokenizer (low-level, avoids HF tokenizer extra_special_tokens issue)
        tokenizer_path = os.path.join(self.model_path, "tokenizer.json")
        self.tokenizer = HFTokenizer.from_file(tokenizer_path)

        # Duration estimator
        self.duration_estimator = RuleDurationEstimator()

        # Generation parameters
        self.num_step = self.config.num_step
        self.guidance_scale = self.config.guidance_scale
        self.t_shift = self.config.t_shift
        self.layer_penalty_factor = self.config.layer_penalty_factor
        self.position_temperature = self.config.position_temperature
        self.class_temperature = self.config.class_temperature
        self.sample_rate = self.config.sample_rate
        self.reference_audio_encoder: OmniVoiceReferenceAudioEncoder | None = None
        self.debug_clone = os.environ.get("OMNIVOICE_DEBUG_CLONE", "").lower() in {"1", "true", "yes", "on"}

    def _encode_text_tokens(self, text: str, *, device: torch.device) -> torch.Tensor:
        encoding = self.tokenizer.encode(text)
        return torch.tensor(encoding.ids, dtype=torch.long, device=device)

    def _get_reference_audio_encoder(self) -> OmniVoiceReferenceAudioEncoder:
        if self.reference_audio_encoder is None:
            self.reference_audio_encoder = OmniVoiceReferenceAudioEncoder(self.model_path, device=str(self.device))
        return self.reference_audio_encoder

    @staticmethod
    def _extract_raw_audio_item(raw_audio: object) -> object | None:
        if raw_audio is None:
            return None
        if isinstance(raw_audio, list) and len(raw_audio) == 1:
            first = raw_audio[0]
            if isinstance(first, (list, tuple)) and len(first) == 2:
                return first
        return raw_audio

    def _resolve_reference_audio(self, raw_audio: object) -> tuple[object, int]:
        raw_audio = self._extract_raw_audio_item(raw_audio)
        if isinstance(raw_audio, tuple) and len(raw_audio) == 2:
            waveform, sample_rate = raw_audio
        elif isinstance(raw_audio, list) and len(raw_audio) == 2 and isinstance(raw_audio[1], (int, float)):
            waveform, sample_rate = raw_audio
        else:
            raise ValueError("OmniVoice Base task requires reference audio as [waveform, sample_rate]")
        return waveform, int(sample_rate)

    def _normalize_ref_audio_tokens(
        self,
        raw_tokens: object,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        if isinstance(raw_tokens, torch.Tensor):
            ref_audio_tokens = raw_tokens
        else:
            ref_audio_tokens = torch.as_tensor(raw_tokens, dtype=torch.long)
        if ref_audio_tokens.dim() == 3 and ref_audio_tokens.shape[0] == 1:
            ref_audio_tokens = ref_audio_tokens.squeeze(0)
        if ref_audio_tokens.dim() != 2:
            raise ValueError("OmniVoice speaker profile requires 'ref_audio_tokens' shaped [num_codebooks, num_frames]")
        if ref_audio_tokens.shape[0] == self.config.num_audio_codebook:
            return ref_audio_tokens.to(device=device, dtype=torch.long).contiguous()
        if ref_audio_tokens.shape[1] == self.config.num_audio_codebook:
            return ref_audio_tokens.transpose(0, 1).to(device=device, dtype=torch.long).contiguous()
        raise ValueError(
            f"OmniVoice speaker profile must have {self.config.num_audio_codebook} codebooks in 'ref_audio_tokens'"
        )

    @torch.inference_mode()
    def forward(self, req: OmniDiffusionRequest) -> DiffusionOutput:
        """Generate speech audio from text.

        Args:
            req: Diffusion request containing text prompt(s).

        Returns:
            DiffusionOutput with audio tensor in .output
        """
        # Extract text from request
        prompt = req.prompts[0] if req.prompts else ""
        task_type = None
        lang = None
        instruct = None
        ref_text = None
        ref_rms = None
        ref_audio_tokens = None
        raw_ref_audio_tokens = None
        raw_ref_audio = None
        if isinstance(prompt, dict):
            text = str(prompt.get("input", prompt.get("text", prompt.get("prompt", "")))).strip()
            task_type = _normalize_optional_text(prompt.get("task_type"))
            lang = _normalize_optional_text(prompt.get("language", prompt.get("lang")))
            instruct = _normalize_optional_text(prompt.get("instructions", prompt.get("instruct")))
            ref_text = _normalize_optional_text(prompt.get("ref_text"))
            raw_ref_audio_tokens = prompt.get("ref_audio_tokens")
            if prompt.get("ref_rms") is not None:
                ref_rms = float(prompt["ref_rms"])
            multi_modal_data = prompt.get("multi_modal_data", {})
            if isinstance(multi_modal_data, dict):
                raw_ref_audio = multi_modal_data.get("audio")
        else:
            text = str(prompt)

        if raw_ref_audio_tokens is not None:
            ref_audio_tokens = self._normalize_ref_audio_tokens(raw_ref_audio_tokens, device=self.device)

        if task_type is None and (ref_text is not None or raw_ref_audio is not None or ref_audio_tokens is not None):
            task_type = "Base"

        if ref_audio_tokens is None and raw_ref_audio is not None and (task_type == "Base" or ref_text is not None):
            if not ref_text:
                return DiffusionOutput(error="OmniVoice voice cloning requires non-empty 'ref_text'")
            waveform, sample_rate = self._resolve_reference_audio(raw_ref_audio)
            encoded = self._get_reference_audio_encoder().encode(waveform, sample_rate, ref_text)
            ref_audio_tokens = encoded.ref_audio_tokens.to(device=self.device, dtype=torch.long)
            ref_text = encoded.ref_text
            ref_rms = encoded.ref_rms

            if self.debug_clone:
                logger.info(
                    "%s",
                    {
                        "input": text,
                        "task_type": task_type or "Base",
                        "ref_audio_tokens": ref_audio_tokens.detach().cpu().tolist(),
                        "ref_text": ref_text,
                        "ref_rms": ref_rms,
                    },
                )

        if ref_audio_tokens is not None:
            raw_ref_audio = None
        if not text:
            return DiffusionOutput(error="Empty text prompt")
        if task_type == "Base" and ref_audio_tokens is None:
            return DiffusionOutput(error="OmniVoice Base task requires 'ref_audio'")
        if task_type != "Base":
            if raw_ref_audio is not None:
                return DiffusionOutput(error="'ref_audio' is only valid for Base task")
            if ref_text is not None:
                return DiffusionOutput(error="'ref_text' is only valid for Base task")
        if ref_audio_tokens is not None and not ref_text:
            return DiffusionOutput(error="OmniVoice voice cloning requires non-empty 'ref_text'")

        device = self.device
        num_cb = self.config.num_audio_codebook
        mask_id = self.config.audio_mask_id

        # Estimate target duration
        ref_duration_text = ref_text or "Nice to meet you."
        ref_duration_tokens = ref_audio_tokens.shape[1] if ref_audio_tokens is not None else 25
        target_len = self.duration_estimator.estimate_duration(text, ref_duration_text, ref_duration_tokens)
        target_len = max(1, int(target_len))

        # Tokenize style and text segments separately to preserve the reference prompt structure.
        style_text = ""
        if ref_audio_tokens is not None:
            style_text += "<|denoise|>"
        style_text += f"<|lang_start|>{lang or 'None'}<|lang_end|>"
        style_text += f"<|instruct_start|>{instruct or 'None'}<|instruct_end|>"
        style_tokens = self._encode_text_tokens(style_text, device=device)

        full_text = _combine_text(text=text, ref_text=ref_text)
        text_tokens = self._encode_text_tokens(f"<|text_start|>{full_text}<|text_end|>", device=device)

        # Build conditional + unconditional batches [2, 8, max_len]
        style_ids = style_tokens.unsqueeze(0).repeat(num_cb, 1)
        text_ids = text_tokens.unsqueeze(0).repeat(num_cb, 1)
        target_ids = torch.full((num_cb, target_len), mask_id, dtype=torch.long, device=device)

        cond_parts = [style_ids, text_ids]
        if ref_audio_tokens is not None:
            cond_parts.append(ref_audio_tokens)
        cond_parts.append(target_ids)
        cond_ids = torch.cat(cond_parts, dim=1)
        cond_len = cond_ids.shape[1]
        cond_audio_start = cond_len - target_len
        if ref_audio_tokens is not None:
            cond_audio_start -= ref_audio_tokens.shape[1]

        uncond_ids = target_ids.clone()
        uncond_len = target_len
        max_len = max(cond_len, uncond_len)
        if uncond_len < max_len:
            pad = torch.full(
                (num_cb, max_len - uncond_len),
                mask_id,
                dtype=torch.long,
                device=device,
            )
            uncond_ids = torch.cat([uncond_ids, pad], dim=1)

        batch_input_ids = torch.stack([cond_ids, uncond_ids])

        batch_audio_mask = torch.zeros(2, max_len, dtype=torch.bool, device=device)
        batch_audio_mask[0, cond_audio_start:cond_len] = True
        batch_audio_mask[1, :uncond_len] = True

        batch_attn_mask = torch.zeros(2, 1, max_len, max_len, dtype=torch.bool, device=device)
        batch_attn_mask[0, :, :cond_len, :cond_len] = True
        batch_attn_mask[1, :, :uncond_len, :uncond_len] = True

        # Run 32-step iterative unmasking
        tokens = self.generator(
            input_ids=batch_input_ids,
            audio_mask=batch_audio_mask,
            attention_mask=batch_attn_mask,
            target_lens=[target_len],
            num_step=self.num_step,
            guidance_scale=self.guidance_scale,
            t_shift=self.t_shift,
            layer_penalty_factor=self.layer_penalty_factor,
            position_temperature=self.position_temperature,
            class_temperature=self.class_temperature,
        )

        # Decode tokens to audio
        audio = self.decoder(tokens)  # [1, 1, samples]
        if ref_rms is not None and 0 < ref_rms < 0.1:
            audio = audio * (ref_rms / 0.1)

        return DiffusionOutput(output=audio)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load weights from model directory (not from the iterator).

        The diffusion model loader passes HF safetensors weights, but OmniVoice
        has custom weight names (llm.* → generator.*, audio_tokenizer.* → decoder.*).
        We load from model_path directly and return all param names to satisfy
        the loader's "all weights initialized" check.
        """
        # Consume the iterator (required by the loader contract)
        for _ in weights:
            pass

        device = self.device
        self.generator.load_weights(self.model_path, device)
        self.generator = self.generator.to(device).eval()
        self.decoder.load_weights(self.model_path, device)
        logger.info("OmniVoice pipeline loaded on %s", device)

        # Return all parameter names to indicate they're initialized
        return {name for name, _ in self.named_parameters()}
