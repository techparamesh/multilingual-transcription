import re
import nltk
import spacy
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords

nltk.download("punkt")
nltk.download("stopwords")

# Load spaCy's model for Lemmatization
nlp = spacy.load("en_core_web_sm")

# Load transcribed text
try:
    with open("transcription.txt", "r", encoding="utf-8") as f:
        text = f.read().strip()
except FileNotFoundError:
    print("❌ Error: Transcription file not found!")
    exit()

# Preprocessing Function
def preprocess_text(text):
    text = text.lower()  # Convert to lowercase
    text = re.sub(r'\d+', '', text)  # Remove numbers
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation

    # Split into sentences first
    sentences = sent_tokenize(text)
    
    stop_words = set(stopwords.words("english"))
    stop_words -= {"not", "no"}  # Keep negations

    all_words = []
    for sentence in sentences:
        words = word_tokenize(sentence)
        words = [word for word in words if word not in stop_words]

        # Lemmatization using spaCy
        doc = nlp(" ".join(words))
        lemmatized_words = [token.lemma_ for token in doc]

        # Keep only meaningful words
        all_words.extend([word for word in lemmatized_words if len(word) > 2])

    if len(all_words) == 0:
        return "error_no_valid_words"

    return " ".join(all_words)

# Apply preprocessing
cleaned_text = preprocess_text(text)

# Save cleaned text
with open("cleaned_transcription.txt", "w", encoding="utf-8") as f:
    f.write(cleaned_text)

# Check for empty document
if cleaned_text == "error_no_valid_words":
    print("⚠ WARNING: Preprocessed text has no valid words. Adjust stopword removal.")
else:
    print("✅ Preprocessing complete! Saved as 'cleaned_transcription.txt'.")
