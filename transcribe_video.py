from faster_whisper import WhisperModel
import whisper  
import subprocess
import os
# print("Im working")
# Function to extract audio from video
def extract_audio(video_path, output_audio="audio.mp3"):
    command = f"ffmpeg -i {video_path} -q:a 0 -map a {output_audio} -y"
    subprocess.run(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return output_audio

# Path to your video file (adjust as needed)
video_file = "uploaded_video.mp4"

# Extract audio
audio_file = extract_audio(video_file)

# Load Faster-Whisper model
model_size = "small"          # Options: tiny, base, small, medium, large-v2
device = "cpu"               # Or "cuda" if you have a GPU
compute_type = "int8"        # "int8" for CPU; "float16" for GPU
model = WhisperModel(model_size, device=device, compute_type=compute_type)

# Detect language
audio_data = whisper.load_audio(audio_file)
detected_language, probability, probabilities_list = model.detect_language(audio_data)

# Decide on transcribe or translate task
task_type = "transcribe" if detected_language == "en" else "translate"

# Transcribe or translate
segments, info = model.transcribe(
    audio_file,
    task=task_type,
    beam_size=5,
    temperature=0.2
)

# Combine segments into full transcript
segments_list = list(segments)
transcript_text = " ".join([segment.text.strip() for segment in segments_list])

# Save transcript
transcription_file = "transcription.txt"
with open(transcription_file, "w", encoding="utf-8") as f:
    f.write(transcript_text)

# Save detected language (optional)
language_file = "language.txt"
with open(language_file, "w", encoding="utf-8") as f:
    f.write(detected_language)

print(f" Transcription complete! Saved to '{transcription_file}'.")
