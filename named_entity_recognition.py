import spacy

# Load spaCy's pre-trained NER model
nlp = spacy.load("en_core_web_trf")

# Load transcribed text
with open("transcription.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Process text with spaCy
doc = nlp(text)

# Extract named entities
entities = {}
for ent in doc.ents:
    entities.setdefault(ent.label_, []).append(ent.text)

# Save named entities to a file
with open("named_entities.txt", "w", encoding="utf-8") as f:
    for label, entity_list in entities.items():
        f.write(f"{label}: {', '.join(set(entity_list))}\n")

# Print extracted entities
print("✅ Named Entity Recognition complete! Results saved in 'named_entities.txt'.")
for label, entity_list in entities.items():
    print(f"{label}: {', '.join(set(entity_list))}")
