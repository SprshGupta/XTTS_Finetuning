###################  This is infer_voicebot.py   for use case of Voice bot this script does not include the  trim silence thing in it ###############
import os
import numpy as np
import torch
import torchaudio
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

# ----------------------------------------
#  User paths – update these if needed:
# ----------------------------------------
CONFIG_PATH = "/home/ubuntu/coqui_tts/TTS/recipes/ljspeech/xtts_v2/run/training/GPT_XTTS_v2_Bilingual_Pinto_Sanyam-June-14-2025_10+41AM-dbf1a08a/config.json"
TOKENIZER_PATH = "/home/ubuntu/coqui_tts/TTS/recipes/ljspeech/xtts_v2/run/training/XTTS_v2_files/vocab.json"
XTTS_CHECKPOINT = "/home/ubuntu/coqui_tts/TTS/recipes/ljspeech/xtts_v2/run/training/GPT_XTTS_v2_Bilingual_Pinto_Sanyam-June-14-2025_10+41AM-dbf1a08a/best_model.pth"
SPEAKER_REFERENCE = "/home/ubuntu/coqui_tts/Dataset/Sanyam/wavs/M1_chunk00009.wav"
OUTPUT_WAV_PATH = "xtts-ft.wav"

# ----------------------------------------
#  Inference parameters
# ----------------------------------------
TEXT_PROMPT = "Hello how can I assist you ?"
LANGUAGE = "hi"
TEMPERATURE = 0.2
SPEED = 0.8         # 0.8 will render speech 20% slower; use >1.0 to speed up
REPETITION_PENALTY = 1.0  # adjust to discourage repetition
SAMPLE_RATE = 24000         # model sample rate

# ----------------------------------------
#  Load model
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

# ----------------------------------------
#  Compute speaker conditioning latents
# ----------------------------------------
print("Computing speaker latents from reference audio...")
gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
    audio_path=[SPEAKER_REFERENCE]
)

# ----------------------------------------
#  Run inference
# ----------------------------------------
print(f"Running inference with temp={TEMPERATURE}, speed={SPEED}, repetition_penalty={REPETITION_PENALTY}")
out = model.inference(
    TEXT_PROMPT,
    LANGUAGE,
    gpt_cond_latent,
    speaker_embedding,
    temperature=TEMPERATURE,
    speed=SPEED,
    repetition_penalty=REPETITION_PENALTY
)

# Extract waveform and save without trimming
wav_np = np.array(out["wav"], dtype=np.float32)
wav_tensor = torch.from_numpy(wav_np).unsqueeze(0)
# ----------------------------------------
#  Save output WAV
# ----------------------------------------
print(f"Saving synthesized speech to {OUTPUT_WAV_PATH}...")
torchaudio.save(OUTPUT_WAV_PATH, wav_tensor, SAMPLE_RATE)

print("Done.")

