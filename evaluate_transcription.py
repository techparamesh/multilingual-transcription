import streamlit as st
import jiwer
import matplotlib.pyplot as plt

# Function to compute WER & CER
def calculate_wer_cer(reference_text, predicted_text):
    wer_score = jiwer.wer(reference_text, predicted_text)
    cer_score = jiwer.cer(reference_text, predicted_text)
    return wer_score, cer_score

# Load reference transcription (ground truth)
try:
    with open("reference_transcription.txt", "r", encoding="utf-8") as f:
        reference_text = f.read()
except FileNotFoundError:
    reference_text = ""

# Load Whisper-generated transcription
try:
    with open("transcription.txt", "r", encoding="utf-8") as f:
        predicted_text = f.read()
except FileNotFoundError:
    predicted_text = ""

if reference_text and predicted_text:
    # Compute WER & CER
    wer, cer = calculate_wer_cer(reference_text, predicted_text)

    # Display results
    st.success("✅ WER & CER Evaluation Complete!")
    st.metric(label="📝 Word Error Rate (WER)", value=f"{wer:.2%}")
    st.metric(label="🔠 Character Error Rate (CER)", value=f"{cer:.2%}")

    # Visualization
    fig, ax = plt.subplots()
    ax.bar(["WER", "CER"], [wer, cer], color=["#3498DB", "#E74C3C"])
    ax.set_ylabel("Error Rate")
    ax.set_ylim(0, 1)
    ax.set_title("WER & CER Comparison")
    st.pyplot(fig)
else:
    st.error("❌ Missing reference or predicted transcription.")
