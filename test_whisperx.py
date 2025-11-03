"""
WhisperX + Pyannote full pipeline
→ Transcribe, align, diarize, and save .txt + .json
"""

import os
import json
from datetime import datetime
import torch
from dotenv import load_dotenv
from pyannote.audio import Pipeline
import whisperx
from pyannote.core import Segment

# ----------------------------
# ⚙️ Setup
# ----------------------------
load_dotenv()  # Load .env file

AUDIO_FILE = "sample.wav"  # change to your input
HF_TOKEN = os.getenv("HUGGINGFACE_HUB_TOKEN")

if HF_TOKEN is None:
    raise ValueError("❌ Hugging Face token not found. Add it to your .env file as HUGGINGFACE_HUB_TOKEN=your_token_here")

device = "cuda" if torch.cuda.is_available() else "cpu"

# ✅ Optional: re-enable TF32 to suppress warning and improve speed
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

print(f"🔹 Running on {device.upper()} | CUDA: {torch.cuda.is_available()}")

# ----------------------------
# 🎧 1. Transcription
# ----------------------------
print("⏳ Step 1: Transcribing audio...")
model = whisperx.load_model("base", device)
result = model.transcribe(AUDIO_FILE)
print("✅ Step 1 complete: Transcribed text segments extracted.")

# ----------------------------
# ⏱️ 2. Alignment
# ----------------------------
print("⏳ Step 2: Performing word-level alignment...")
model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
aligned_result = whisperx.align(result["segments"], model_a, metadata, AUDIO_FILE, device)
print("✅ Step 2 complete: Alignment successful.")

# ----------------------------
# 🗣️ 3. Diarization
# ----------------------------
print("⏳ Step 3: Running speaker diarization (Pyannote)...")
pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=HF_TOKEN)
diarization = pipeline(AUDIO_FILE)

print("✅ Step 3 complete: Diarization successful.")

# Preview diarization
print("\n🔍 Diarization preview:")
for turn, _, speaker in diarization.itertracks(yield_label=True):
    print(f"{turn.start:.2f}s - {turn.end:.2f}s: {speaker}")

# ----------------------------
# 🔗 4. Manual speaker assignment
# ----------------------------
print("\n🔗 Step 4: Assigning speaker labels to segments...")

# Convert diarization results into list
speaker_segments = []
for turn, _, speaker in diarization.itertracks(yield_label=True):
    speaker_segments.append({
        "start": turn.start,
        "end": turn.end,
        "speaker": speaker
    })

# Assign speakers based on overlap
final_segments = []
for seg in aligned_result["segments"]:
    seg_start = seg["start"]
    seg_end = seg["end"]
    overlaps = [
        s for s in speaker_segments
        if not (s["end"] <= seg_start or s["start"] >= seg_end)
    ]
    if overlaps:
        overlap_durations = [
            min(seg_end, s["end"]) - max(seg_start, s["start"])
            for s in overlaps
        ]
        best_speaker = overlaps[overlap_durations.index(max(overlap_durations))]["speaker"]
    else:
        best_speaker = "Unknown"

    final_segments.append({
        "start": seg_start,
        "end": seg_end,
        "text": seg["text"].strip(),
        "speaker": best_speaker
    })

final_result = {"segments": final_segments}
print("✅ Step 4 complete: Speaker assignment finished.")

# ----------------------------
# 🧹 5. Normalize speaker names
# ----------------------------
print("🧹 Step 5: Normalizing speaker labels...")
speaker_map = {}
counter = 1
for seg in final_result["segments"]:
    spk = seg["speaker"]
    if spk not in speaker_map and spk != "Unknown":
        speaker_map[spk] = f"Speaker {counter}"
        counter += 1
for seg in final_result["segments"]:
    seg["speaker"] = speaker_map.get(seg["speaker"], "Speaker ?")

unique_speakers = sorted(set([s["speaker"] for s in final_result["segments"]]))
print(f"✅ Speaker labels normalized: {unique_speakers}")

# ----------------------------
# 💾 6. Save outputs
# ----------------------------
print("💾 Step 6: Saving outputs...")
output_dir = "whisperx_output"
os.makedirs(output_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

txt_path = os.path.join(output_dir, f"transcript_{timestamp}.txt")
json_path = os.path.join(output_dir, f"transcript_{timestamp}.json")

with open(txt_path, "w", encoding="utf-8") as f_txt:
    for seg in final_result["segments"]:
        f_txt.write(f"[{seg['start']:.2f}-{seg['end']:.2f}] {seg['speaker']}: {seg['text']}\n")

with open(json_path, "w", encoding="utf-8") as f_json:
    json.dump(final_result, f_json, indent=2, ensure_ascii=False)

print(f"\n✅ Files saved successfully:\n📄 {txt_path}\n📄 {json_path}")
print("\n🎉 Done — full speaker-attributed transcription complete.")
print("\n testing...")
