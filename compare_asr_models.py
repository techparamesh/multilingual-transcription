import streamlit as st
import jiwer
import matplotlib.pyplot as plt

# Sample ASR transcriptions (Replace with real ASR-generated text)
models = {
    "Whisper": "The quick brown fox jumps over the lazy dog",
    "Google ASR": "The fast brown fox jumps over the lazy dog",
    "IBM Watson": "The quick brown fox jumped over the lazy dog"
}

# Load reference transcription
try:
    with open("reference_transcription.txt", "r", encoding="utf-8") as f:
        reference_text = f.read()
except FileNotFoundError:
    reference_text = ""

if reference_text:
    # Compute WER & CER for each ASR model
    results = {model: (jiwer.wer(reference_text, text), jiwer.cer(reference_text, text)) for model, text in models.items()}

    # Display results
    st.success("✅ ASR Model Comparison Complete!")
    for model, (wer, cer) in results.items():
        st.write(f"**{model}**")
        st.metric(label="📝 WER", value=f"{wer:.2%}")
        st.metric(label="🔠 CER", value=f"{cer:.2%}")

    # Visualization
    fig, ax = plt.subplots()
    model_names = list(results.keys())
    wer_values = [results[m][0] for m in model_names]
    cer_values = [results[m][1] for m in model_names]

    ax.bar(model_names, wer_values, color="blue", alpha=0.6, label="WER")
    ax.bar(model_names, cer_values, color="red", alpha=0.6, label="CER", bottom=wer_values)
    ax.set_ylabel("Error Rate")
    ax.set_title("WER & CER Comparison Across ASR Models")
    ax.legend()
    st.pyplot(fig)
else:
    st.error("❌ Missing reference transcription.")
