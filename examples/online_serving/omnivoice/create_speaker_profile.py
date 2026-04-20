"""Create a persisted OmniVoice speaker profile (.pt) from reference audio."""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf

from vllm_omni.model_executor.models.omnivoice.reference_audio import _resolve_model_dir
from vllm_omni.model_executor.models.omnivoice.reference_audio import OmniVoiceReferenceAudioEncoder
from vllm_omni.model_executor.models.omnivoice.speaker_profile import (
    normalize_omnivoice_speaker_name,
    save_omnivoice_speaker_profile,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an OmniVoice speaker profile")
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="Model name or local path")
    parser.add_argument("--reference-audio", required=True, help="Reference audio file path")
    parser.add_argument("--reference-text", required=True, help="Transcript of the reference audio")
    parser.add_argument("--speaker-name", required=True, help="Speaker name to store in the profile")
    parser.add_argument("--speaker-description", default=None, help="Optional speaker description")
    parser.add_argument(
        "--output",
        default=None,
        help="Output .pt path. Defaults to <model_dir>/speaker_profiles/<speaker-name>.pt.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    speaker_name = normalize_omnivoice_speaker_name(args.speaker_name)
    if args.output:
        output_path = Path(args.output)
    else:
        model_dir = Path(_resolve_model_dir(args.model))
        output_path = model_dir / "speaker_profiles" / f"{speaker_name}.pt"

    waveform, sample_rate = sf.read(args.reference_audio, always_2d=False)
    encoder = OmniVoiceReferenceAudioEncoder(args.model)
    encoded_reference = encoder.encode(
        waveform=waveform,
        sample_rate=int(sample_rate),
        ref_text=args.reference_text,
    )
    save_omnivoice_speaker_profile(
        output_path=output_path,
        name=speaker_name,
        encoded_reference=encoded_reference,
        speaker_description=args.speaker_description,
    )
    print(f"Saved OmniVoice speaker profile to {output_path}")


if __name__ == "__main__":
    main()
