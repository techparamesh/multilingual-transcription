import yake

# Load cleaned transcription
with open("cleaned_transcription.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Extract keywords
def extract_keywords(text, num_keywords=10):
    keyword_extractor = yake.KeywordExtractor()
    keywords = keyword_extractor.extract_keywords(text)
    return [word for word, score in keywords[:num_keywords]]

keywords = extract_keywords(text)

# Save keywords
with open("keywords.txt", "w", encoding="utf-8") as f:
    f.write(", ".join(keywords))

print("✅ Keywords extracted and saved in 'keywords.txt'.")
print("Extracted Keywords:", keywords)
