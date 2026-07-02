from transformers import pipeline
import textwrap

# Load summarization model
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# Load transcribed text
with open("transcription.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Function to split text into chunks within the model limit
def split_text(text, chunk_size=1024):
    return textwrap.wrap(text, chunk_size)

# Split text if it exceeds the model limit
text_chunks = split_text(text)

# Summarize each chunk and combine results
summary_list = [summarizer(chunk, max_length=150, min_length=50, do_sample=False)[0]['summary_text'] for chunk in text_chunks]

# Combine all summaries
final_summary = " ".join(summary_list)

# Save summary
with open("summary.txt", "w", encoding="utf-8") as f:
    f.write(final_summary)

# Print summary
print("✅ Summarization complete! Summary saved in 'summary.txt'.")
print("\nGenerated Summary:\n", final_summary)
