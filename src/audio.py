import io
import math
import time
import wave

from config import CONFIG
from state import DeadlineExpired

whisper_model = None
whisper_processor = None


def load_whisper(allow_download=False):
    """Load and warm up the Whisper model on CPU."""
    global whisper_model, whisper_processor
    from importlib import import_module

    import_module("scipy.signal")
    if whisper_model is not None:
        return
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    settings = {"cache_dir": CONFIG["cache_dir"], "local_files_only": not allow_download}
    processor = AutoProcessor.from_pretrained("openai/whisper-base.en", **settings)
    model = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-base.en", **settings).to("cpu").eval()
    audio = processor([np.zeros(16000, dtype=np.float32)], sampling_rate=16000,
                      return_attention_mask=True, return_tensors="pt")
    with torch.inference_mode():
        model.generate(**audio, max_new_tokens=1)
    whisper_processor, whisper_model = processor, model
    print("Whisper ready on CPU.", flush=True)


def transcribe_course_question(question, api, deadline):
    """Download course audio and return the transcribed question and options."""
    import numpy as np
    import torch
    from scipy.signal import resample_poly

    paths = [question["audio"], *(option["audio"] for option in question["options"])]
    recordings = []
    for path in paths:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DeadlineExpired("No time left to download the audio.")
        with wave.open(io.BytesIO(api.audio(path, timeout=min(5.0, remaining))), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise ValueError("Expected a mono 16-bit PCM course recording.")
            rate = wav.getframerate()
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
        if rate != 16000:
            factor = math.gcd(16000, rate)
            samples = resample_poly(samples, 16000 // factor, rate // factor)
        recordings.append(samples)

    audio = whisper_processor(recordings, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise DeadlineExpired("No time left to transcribe the audio.")
    with torch.inference_mode():
        tokens = whisper_model.generate(**audio, max_new_tokens=200, max_time=remaining)
    transcripts = [text.strip() for text in whisper_processor.batch_decode(tokens, skip_special_tokens=True)]
    if time.monotonic() >= deadline:
        raise DeadlineExpired("Audio transcription used the remaining time.")
    if len(transcripts) != len(paths) or not all(transcripts):
        raise ValueError("One or more recordings had no transcript.")
    return {"id": question["id"], "text": transcripts[0],
            "options": [{"id": option["id"], "text": text}
                        for option, text in zip(question["options"], transcripts[1:], strict=True)]}
