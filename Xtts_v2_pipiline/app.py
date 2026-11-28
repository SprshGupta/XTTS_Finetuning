import os
import numpy as np
import torch
import torchaudio
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

# ----------------------------------------
#  User paths – update these if needed:
# ----------------------------------------
CONFIG_PATH = "/home/ubuntu/coqui_tts/TTS/recipes/ljspeech/xtts_v2/run/training/GPT_XTTS_v2_Bilingual_Pinto_Sanyam-June-14-2025_10+41AM-dbf1a08a/config.json"
TOKENIZER_PATH = "/home/ubuntu/coqui_tts/TTS/recipes/ljspeech/xtts_v2/run/training/XTTS_v2_files/vocab.json"
XTTS_CHECKPOINT = "/home/ubuntu/coqui_tts/TTS/recipes/ljspeech/xtts_v2/run/training/GPT_XTTS_v2_Bilingual_Pinto_Sanyam-June-14-2025_10+41AM-dbf1a08a/best_model.pth"
# SPEAKER_REFERENCE = "/home/ubuntu/coqui_tts/Dataset/Pinto/wavs/M1_chunk00017.wav"  #Pinto
# /home/ubuntu/coqui_tts/Dataset/Sanyam/wavs/M2_chunk03959.wav

# SPEAKER_REFERENCE = "/home/ubuntu/coqui_tts/Dataset/Sanyam/wavs/M1_chunk00009.wav" #Sanyam
SPEAKER_REFERENCE = "/home/ubuntu/coqui_tts/Dataset/Sanyam/wavs/M2_chunk03959.wav"
# ----------------------------------------
#  FastAPI service setup
# ----------------------------------------
app = FastAPI(title="XTTS Trim & Penalty Service")

class SynthesisRequest(BaseModel):
    text: str
    language: str = "hi"
    temperature: float = 0.2
    speed: float = 0.8
    repetition_penalty: float = 1.0
    trim_silence: bool = True
    trim_threshold: float = 0.02
    fade_duration_ms: int = 10

# ----------------------------------------
#  Load model at startup
# ----------------------------------------
print("Loading XTTS model...")
config = XttsConfig()
config.load_json(CONFIG_PATH)
model = Xtts.init_from_config(config)
model.load_checkpoint(
    config,
    checkpoint_path=XTTS_CHECKPOINT,
    vocab_path=TOKENIZER_PATH,
    use_deepspeed=True
)
model.cuda()
model.eval()
print("Computing speaker latents...")
gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
    audio_path=[SPEAKER_REFERENCE]
)

@app.post("/synthesize")
def synthesize(req: SynthesisRequest):
    try:
        # Run inference
        out = model.inference(
            req.text,
            req.language,
            gpt_cond_latent,
            speaker_embedding,
            temperature=req.temperature,
            speed=req.speed,
            repetition_penalty=req.repetition_penalty
        )
        wav_np = np.array(out["wav"], dtype=np.float32)

        # Trim silence and fade if requested
        if req.trim_silence:
            indices = np.where(np.abs(wav_np) > req.trim_threshold)[0]
            if indices.size > 0:
                start, end = indices[0], indices[-1]
                trimmed = wav_np[start:end+1]
                fade_samples = int(24000 * req.fade_duration_ms / 1000)
                fade_in = np.linspace(0.0, 1.0, fade_samples)
                fade_out = np.linspace(1.0, 0.0, fade_samples)
                trimmed[:fade_samples] *= fade_in
                trimmed[-fade_samples:] *= fade_out
                wav_np = trimmed
        
        # Stream response
        wav_tensor = torch.from_numpy(wav_np).unsqueeze(0)
        buffer = torch.io.BytesIO() if hasattr(torch, 'io') else __import__('io').BytesIO()
        torchaudio.save(buffer, wav_tensor, 24000, format='wav')
        buffer.seek(0)
        return StreamingResponse(buffer, media_type='audio/wav')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ----------------------------------------
#  Entry point for local run
# ----------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)




# curl -X POST http://localhost:8000/synthesize \
#   -H "Content-Type: application/json" \
#   -d '{
#         "text": "ओवरबुकिंग के कारण बोर्डिंग से इंकार किए जाने पर एयरलाइन की मुआवजा नीति क्या है, और आवश्यकता पड़ने पर मैं दावा कैसे कर सकता हूँ?",
#         "language": "hi",
#         "temperature": 0.2,
#         "speed": 0.8,
#         "repetition_penalty": 1.0,
#         "trim_silence": true,
#         "trim_threshold": 0.02,
#         "fade_duration_ms": 10
#       }' \
#   --output output.wav
