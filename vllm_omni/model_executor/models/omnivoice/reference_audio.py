# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OmniVoice reference-audio preprocessing and tokenization helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
from vllm.logger import init_logger

try:
    import torchaudio
except ImportError:
    torchaudio = None

try:
    from pydub import AudioSegment
    from pydub.silence import detect_leading_silence, detect_nonsilent, split_on_silence
except ImportError:
    AudioSegment = None
    detect_leading_silence = None
    detect_nonsilent = None
    split_on_silence = None

logger = init_logger(__name__)


def _add_punctuation(text: str) -> str:
    text = text.strip()
    if not text:
        return text

    end_punctuation = {
        ";",
        ":",
        ",",
        ".",
        "!",
        "?",
        "…",
        ")",
        "]",
        "}",
        '"',
        "'",
        "；",
        "：",
        "，",
        "。",
        "！",
        "？",
        "、",
        "……",
        "）",
        "】",
    }
    if text[-1] in end_punctuation:
        return text

    is_chinese = any("\u4e00" <= char <= "\u9fff" for char in text)
    return text + ("。" if is_chinese else ".")


def _resample_waveform(waveform: torch.Tensor, original_sr: int, target_sr: int) -> torch.Tensor:
    if original_sr == target_sr:
        return waveform
    if torchaudio is not None:
        return torchaudio.functional.resample(waveform, original_sr, target_sr)

    target_len = max(1, int(round(waveform.shape[-1] * target_sr / original_sr)))
    return torch.nn.functional.interpolate(
        waveform.unsqueeze(0),
        size=target_len,
        mode="linear",
        align_corners=False,
    ).squeeze(0)


def _prepare_waveform_tensor(
    waveform: torch.Tensor | np.ndarray | list[float],
    sample_rate: int,
    target_sr: int,
) -> torch.Tensor:
    if isinstance(waveform, list):
        waveform = np.asarray(waveform, dtype=np.float32)

    if isinstance(waveform, np.ndarray):
        audio_np = waveform
        if audio_np.ndim > 1 and audio_np.shape[0] > audio_np.shape[1]:
            audio_np = audio_np.T
        if np.issubdtype(audio_np.dtype, np.integer):
            max_val = max(np.iinfo(audio_np.dtype).max, 1)
            audio_np = audio_np.astype(np.float32) / max_val
        else:
            audio_np = audio_np.astype(np.float32, copy=False)
        waveform = torch.from_numpy(audio_np)

    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.size(0) > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    waveform = waveform.float()

    if sample_rate != target_sr:
        waveform = _resample_waveform(waveform, sample_rate, target_sr)

    return waveform.contiguous()


def _audiosegment_to_tensor(audio_segment: AudioSegment) -> torch.Tensor:
    audio_data = np.array(audio_segment.get_array_of_samples()).astype(np.float32) / 32768.0
    if audio_segment.channels == 1:
        return torch.from_numpy(audio_data).unsqueeze(0)
    return torch.from_numpy(audio_data.reshape(-1, audio_segment.channels).T)


def _tensor_to_audiosegment(waveform: torch.Tensor, sample_rate: int) -> AudioSegment:
    audio_np = waveform.detach().cpu().numpy()
    audio_np = (audio_np * 32768.0).clip(-32768, 32767).astype(np.int16)
    if audio_np.shape[0] > 1:
        audio_np = audio_np.transpose(1, 0).reshape(-1)
    return AudioSegment(
        data=audio_np.tobytes(),
        sample_width=2,
        frame_rate=sample_rate,
        channels=waveform.shape[0],
    )


def _remove_silence_edges(
    audio: AudioSegment,
    lead_sil: int = 100,
    trail_sil: int = 300,
    silence_threshold: float = -50,
) -> AudioSegment:
    start_idx = detect_leading_silence(audio, silence_threshold=silence_threshold)
    start_idx = max(0, start_idx - lead_sil)
    audio = audio[start_idx:]

    audio = audio.reverse()
    start_idx = detect_leading_silence(audio, silence_threshold=silence_threshold)
    start_idx = max(0, start_idx - trail_sil)
    return audio[start_idx:].reverse()


def _remove_silence(
    waveform: torch.Tensor,
    sample_rate: int,
    mid_sil: int = 200,
    lead_sil: int = 100,
    trail_sil: int = 200,
) -> torch.Tensor:
    if AudioSegment is None or split_on_silence is None or detect_leading_silence is None:
        logger.warning("pydub is not available; skipping OmniVoice silence removal.")
        return waveform

    audio = _tensor_to_audiosegment(waveform, sample_rate)
    if mid_sil > 0:
        non_silent_segments = split_on_silence(
            audio,
            min_silence_len=mid_sil,
            silence_thresh=-50,
            keep_silence=mid_sil,
            seek_step=10,
        )
        merged = AudioSegment.silent(duration=0)
        for segment in non_silent_segments:
            merged += segment
        audio = merged

    audio = _remove_silence_edges(audio, lead_sil=lead_sil, trail_sil=trail_sil, silence_threshold=-50)
    return _audiosegment_to_tensor(audio)


def _trim_long_audio(
    waveform: torch.Tensor,
    sample_rate: int,
    max_duration: float = 20.0,
    min_duration: float = 3.0,
    trim_threshold: float = 20.0,
) -> torch.Tensor:
    if AudioSegment is None or detect_nonsilent is None:
        logger.warning("pydub is not available; skipping OmniVoice long-reference trimming.")
        return waveform

    duration = waveform.size(-1) / sample_rate
    if duration <= trim_threshold:
        return waveform

    audio = _tensor_to_audiosegment(waveform, sample_rate)
    non_silent = detect_nonsilent(audio, min_silence_len=100, silence_thresh=-40, seek_step=10)
    if not non_silent:
        return waveform

    max_ms = int(max_duration * 1000)
    min_ms = int(min_duration * 1000)
    best_split = 0
    for start, end in non_silent:
        if start > best_split and start <= max_ms:
            best_split = start
        if end > max_ms:
            break

    if best_split < min_ms:
        best_split = min(max_ms, len(audio))

    return _audiosegment_to_tensor(audio[:best_split])


def _resolve_model_dir(model_ref: str) -> str:
    if os.path.isdir(model_ref):
        return model_ref
    from huggingface_hub import snapshot_download

    return snapshot_download(model_ref)


@dataclass
class OmniVoiceEncodedReference:
    ref_audio_tokens: torch.Tensor
    ref_text: str
    ref_rms: float
    sample_rate: int
    num_samples: int


class OmniVoiceReferenceAudioEncoder:
    """Encodes raw reference audio into OmniVoice clone codebooks."""

    def __init__(self, model_ref: str, device: str | None = None):
        try:
            from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel
        except ImportError as exc:
            raise ImportError(
                "OmniVoice reference-audio encoding requires transformers with HiggsAudioV2TokenizerModel support."
            ) from exc

        model_dir = _resolve_model_dir(model_ref)
        audio_tokenizer_path = os.path.join(model_dir, "audio_tokenizer")
        if not os.path.isdir(audio_tokenizer_path):
            audio_tokenizer_path = "eustlb/higgs-audio-v2-tokenizer"

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(audio_tokenizer_path)
        self.audio_tokenizer = HiggsAudioV2TokenizerModel.from_pretrained(
            audio_tokenizer_path,
            device_map=self.device,
        )
        self.audio_tokenizer.eval()
        self.sample_rate = int(self.feature_extractor.sampling_rate)
        self.hop_length = int(getattr(self.audio_tokenizer.config, "hop_length", 0) or 0)

    @torch.inference_mode()
    def encode(
        self,
        waveform: torch.Tensor | np.ndarray | list[float],
        sample_rate: int,
        ref_text: str,
        *,
        preprocess_prompt: bool = True,
    ) -> OmniVoiceEncodedReference:
        clean_ref_text = ref_text.strip() if ref_text and ref_text.strip() else None
        if clean_ref_text is None:
            raise ValueError("OmniVoice backend reference-audio encoding currently requires non-empty 'ref_text'")

        ref_wav = _prepare_waveform_tensor(waveform, sample_rate, self.sample_rate)

        ref_rms = torch.sqrt(torch.mean(torch.square(ref_wav))).item()
        if 0 < ref_rms < 0.1:
            ref_wav = ref_wav * (0.1 / ref_rms)

        if preprocess_prompt:
            if ref_wav.size(-1) / self.sample_rate > 20.0:
                logger.warning(
                    "Reference audio is %.1fs long (>20s) and ref_text was provided, so automatic trimming is skipped.",
                    ref_wav.size(-1) / self.sample_rate,
                )

            processed_ref_wav = _remove_silence(ref_wav, self.sample_rate, mid_sil=200, lead_sil=100, trail_sil=200)
            if processed_ref_wav.size(-1) > 0:
                ref_wav = processed_ref_wav
            else:
                logger.warning("Reference audio became empty after silence removal; using the untrimmed waveform.")

            clean_ref_text = _add_punctuation(clean_ref_text)

        if self.hop_length > 0:
            clip_size = int(ref_wav.size(-1) % self.hop_length)
            if clip_size > 0 and ref_wav.size(-1) > clip_size:
                ref_wav = ref_wav[:, :-clip_size]

        if ref_wav.size(-1) == 0:
            raise ValueError("Reference audio became empty after OmniVoice preprocessing")

        logger.info("OmniVoice backend ref_audio prepared: samples=%d sr=%d", ref_wav.size(-1), self.sample_rate)

        encoded = self.audio_tokenizer.encode(ref_wav.unsqueeze(0).to(self.device))
        if hasattr(encoded, "audio_codes"):
            ref_audio_tokens = encoded.audio_codes.squeeze(0)
        else:
            ref_audio_tokens = encoded.squeeze(0) if encoded.dim() == 3 else encoded

        logger.info("OmniVoice backend ref_audio_tokens shape=%s", tuple(ref_audio_tokens.shape))

        return OmniVoiceEncodedReference(
            ref_audio_tokens=ref_audio_tokens.detach().cpu(),
            ref_text=clean_ref_text,
            ref_rms=ref_rms,
            sample_rate=self.sample_rate,
            num_samples=int(ref_wav.size(-1)),
        )
