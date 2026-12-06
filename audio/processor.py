"""
Audio Processor
MOSS-TTS-Nano (TTS), GigaAM-v4 (ASR), Qwen-Audio-Tiny (Audio Understanding).
"""

import logging
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False

logger = logging.getLogger(__name__)


class TTSModel:
    """MOSS-TTS-Nano TTS model."""

    def __init__(self, model_path: str, sample_rate: int = 24000, device: str = "cpu"):
        if not ONNX_AVAILABLE:
            raise RuntimeError("onnxruntime not installed")

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.sample_rate = sample_rate
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

    def synthesize(self, text: str, voice: str = "default") -> np.ndarray:
        """Synthesize speech from text."""
        # Placeholder - real implementation needs text preprocessing and vocoder
        # This would typically involve:
        # 1. Text -> phonemes (using G2P)
        # 2. Phonemes -> model -> mel spectrogram
        # 3. Mel spectrogram -> vocoder -> waveform
        logger.warning("TTS synthesis not fully implemented - returning silence")
        return np.zeros(self.sample_rate, dtype=np.float32)


class ASRModel:
    """GigaAM-v4 ASR model."""

    def __init__(self, model_path: str, sample_rate: int = 16000, device: str = "cpu"):
        if not ONNX_AVAILABLE:
            raise RuntimeError("onnxruntime not installed")

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.sample_rate = sample_rate

    def transcribe(self, audio_path: str) -> str:
        """Transcribe audio to text."""
        # Load and resample audio
        if not SOUNDFILE_AVAILABLE or not LIBROSA_AVAILABLE:
            raise RuntimeError("soundfile and librosa required for ASR")

        audio, sr = sf.read(audio_path)
        if sr != self.sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)

        # Preprocess
        # Real implementation needs feature extraction (fbank/mfcc)
        logger.warning("ASR transcription not fully implemented")
        return "[ASR not implemented - model placeholder]"


class AudioUnderstandingModel:
    """Qwen-Audio-Tiny for audio understanding."""

    def __init__(self, model_path: str, device: str = "cpu"):
        if not LLAMA_CPP_AVAILABLE:
            raise RuntimeError("llama-cpp-python not installed")

        n_gpu_layers = -1 if device in ("cuda", "metal") else 0
        self.llm = Llama(model_path=model_path, n_gpu_layers=n_gpu_layers, verbose=False)

    def understand(self, audio_path: str, question: str) -> str:
        """Answer question about audio content."""
        # Qwen-Audio typically takes audio features + text prompt
        # This is a placeholder
        prompt = f"""Analyze the audio and answer the question.

Question: {question}

Answer:"""

        response = self.llm(prompt, max_tokens=256, temperature=0.3)
        return response["choices"][0]["text"].strip()


# Global instances
_tts: Optional[TTSModel] = None
_asr: Optional[ASRModel] = None
_audio_understanding: Optional[AudioUnderstandingModel] = None


def _get_tts(config: Optional[Dict] = None) -> TTSModel:
    global _tts
    if _tts is not None:
        return _tts

    model_path = config.get("models", {}).get("tts", {}).get("path", "models/moss-tts-nano.onnx") if config else "models/moss-tts-nano.onnx"
    sample_rate = config.get("models", {}).get("tts", {}).get("sample_rate", 24000) if config else 24000
    device = config.get("models", {}).get("tts", {}).get("device", "cpu") if config else "cpu"

    if Path(model_path).exists():
        _tts = TTSModel(model_path, sample_rate, device)
    else:
        logger.warning(f"TTS model not found: {model_path}")
        _tts = MockTTS(sample_rate)

    return _tts


def _get_asr(config: Optional[Dict] = None) -> ASRModel:
    global _asr
    if _asr is not None:
        return _asr

    model_path = config.get("models", {}).get("asr", {}).get("path", "models/gigaam-v4.onnx") if config else "models/gigaam-v4.onnx"
    sample_rate = config.get("models", {}).get("asr", {}).get("sample_rate", 16000) if config else 16000
    device = config.get("models", {}).get("asr", {}).get("device", "cpu") if config else "cpu"

    if Path(model_path).exists():
        _asr = ASRModel(model_path, sample_rate, device)
    else:
        logger.warning(f"ASR model not found: {model_path}")
        _asr = MockASR()

    return _asr


def _get_audio_understanding(config: Optional[Dict] = None) -> AudioUnderstandingModel:
    global _audio_understanding
    if _audio_understanding is not None:
        return _audio_understanding

    model_path = config.get("models", {}).get("audio_understanding", {}).get("path", "models/qwen-audio-3.1-tiny.Q4_K_M.gguf") if config else "models/qwen-audio-3.1-tiny.Q4_K_M.gguf"
    device = config.get("models", {}).get("audio_understanding", {}).get("device", "cpu") if config else "cpu"

    if Path(model_path).exists():
        _audio_understanding = AudioUnderstandingModel(model_path, device)
    else:
        logger.warning(f"Audio understanding model not found: {model_path}")
        _audio_understanding = MockAudioUnderstanding()

    return _audio_understanding


class MockTTS:
    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate

    def synthesize(self, text: str, voice: str = "default") -> np.ndarray:
        # Generate simple beep as placeholder
        t = np.linspace(0, 1, self.sample_rate)
        return 0.1 * np.sin(2 * np.pi * 440 * t).astype(np.float32)


class MockASR:
    def transcribe(self, audio_path: str) -> str:
        return "[Mock ASR: Audio transcription not available]"


class MockAudioUnderstanding:
    def understand(self, audio_path: str, question: str) -> str:
        return f"[Mock Audio Understanding: Cannot analyze {audio_path}. Question: {question}]"


async def tts_speak(text: str, voice: str = "default", config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Convert text to speech.

    Args:
        text: Text to synthesize
        voice: Voice selection
        config: Optional configuration

    Returns:
        Dict with audio file path
    """
    try:
        tts = _get_tts(config)
        audio = tts.synthesize(text, voice)

        # Save to file
        output_dir = Path("output/audio")
        output_dir.mkdir(parents=True, exist_ok=True)

        import time
        output_path = output_dir / f"tts_{int(time.time())}.wav"

        if SOUNDFILE_AVAILABLE:
            import soundfile as sf
            sf.write(str(output_path), audio, tts.sample_rate)
        else:
            # Fallback: write raw
            output_path = output_dir / f"tts_{int(time.time())}.raw"
            audio.tofile(output_path)

        return {
            "success": True,
            "output_path": str(output_path),
            "sample_rate": tts.sample_rate,
            "duration": len(audio) / tts.sample_rate,
        }

    except Exception as e:
        logger.exception("TTS failed")
        return {"success": False, "error": str(e)}


async def asr_transcribe(audio_path: str, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Transcribe audio to text.

    Args:
        audio_path: Path to audio file
        config: Optional configuration

    Returns:
        Dict with transcription
    """
    try:
        asr = _get_asr(config)
        transcription = asr.transcribe(audio_path)

        return {
            "success": True,
            "transcription": transcription,
            "audio_path": audio_path,
        }

    except Exception as e:
        logger.exception("ASR failed")
        return {"success": False, "error": str(e)}


async def audio_understand(audio_path: str, question: str, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Understand audio content.

    Args:
        audio_path: Path to audio file
        question: Question about audio
        config: Optional configuration

    Returns:
        Dict with answer
    """
    try:
        au = _get_audio_understanding(config)
        answer = au.understand(audio_path, question)

        return {
            "success": True,
            "answer": answer,
            "audio_path": audio_path,
            "question": question,
        }

    except Exception as e:
        logger.exception("Audio understanding failed")
        return {"success": False, "error": str(e)}