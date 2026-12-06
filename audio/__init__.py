"""
Audio Module
TTS (MOSS-TTS-Nano), ASR (GigaAM-v4), Audio Understanding (Qwen-Audio-Tiny).
"""

from .processor import tts_speak, asr_transcribe, audio_understand, AudioProcessor

__all__ = ["tts_speak", "asr_transcribe", "audio_understand", "AudioProcessor"]