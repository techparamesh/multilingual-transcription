import gensim
import gensim.corpora as corpora
import nltk
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import pyLDAvis
import pyLDAvis.gensim_models
import os

nltk.download("punkt")
nltk.download("stopwords")

# Load cleaned text
try:
    with open("cleaned_transcription.txt", "r", encoding="utf-8") as f:
        text = f.read().strip()
except FileNotFoundError:
    print("❌ Error: Cleaned transcription file not found!")
    exit()

# Ensure text is not empty
if not text:
    print("❌ Error: No valid text available for topic modeling.")
    exit()

# 📜 **Print first 300 characters to verify input**
print("📜 First 300 characters of cleaned text:")
print(text[:300])

# **Better Sentence Splitting**
sentences = re.split(r'[.!?]', text)  # Use punctuation-based splitting
sentences = [s.strip() for s in sentences if len(s.strip()) > 5]  # Remove very short sentences

if len(sentences) == 0:
    print("❌ Error: No valid sentences detected after splitting.")
    exit()

print(f"✅ Found {len(sentences)} sentences.")

# **Preprocess each sentence**
# def preprocess_text(text):
#     stop_words = set(stopwords.words("english"))
    
#     # **Keep negations ("not", "no") and small meaningful words**
#     stop_words -= {"not", "no"}

#     words = word_tokenize(text.lower())
#     return [word for word in words if word.isalnum() and word not in stop_words]
def preprocess_text(text):
    stop_words = set(stopwords.words("english"))
    
    # **Keep negations but remove frequent uninformative words**
    stop_words -= {"not", "no"}
    
    # **Manually remove uninformative words**
    custom_stopwords = {"like", "really", "think", "would", "get", "let", "say", "flower", "make", "thing", "know", "want"}
    
    words = word_tokenize(text.lower())
    return [word for word in words if word.isalnum() and word not in stop_words and word not in custom_stopwords]

# **Convert sentences into tokenized lists**
tokenized_sentences = [preprocess_text(sentence) for sentence in sentences]

# **Ensure valid words remain**
valid_sentences = [tokens for tokens in tokenized_sentences if tokens]
if len(valid_sentences) == 0:
    print("❌ Error: No valid words remain after preprocessing. Adjust stopword filtering.")
    exit()

print(f"✅ Tokenized sentences contain {sum(len(tokens) for tokens in valid_sentences)} words in total.")

# **Create dictionary & corpus**
dictionary = corpora.Dictionary(valid_sentences)

# **Less aggressive filtering**
dictionary.filter_extremes(no_below=1, no_above=1.0)  # Keep all words

corpus = [dictionary.doc2bow(tokens) for tokens in valid_sentences]

# **Check for empty dictionary or corpus**
if len(dictionary) == 0 or len(corpus) == 0:
    print("❌ Error: No valid words remaining after filtering extreme words. Adjust stopword removal or corpus size.")
    exit()

print(f"✅ Dictionary contains {len(dictionary)} unique words.")

# **Train LDA model**
num_topics = 5  # Adjustable
lda_model = gensim.models.LdaModel(
    corpus, num_topics=num_topics, id2word=dictionary, passes=15, random_state=42
)

# **Check if LDA generated topics**
topics = lda_model.print_topics(num_words=7)
if not topics:
    print("❌ Error: LDA model failed to generate topics.")
    exit()

# **Save topics to file**
with open("topics.txt", "w", encoding="utf-8") as f:
    for i, topic in topics:
        f.write(f"Topic {i+1}: {topic}\n")

print("✅ Topic modeling complete! Topics saved in 'topics.txt'.")

# 🔹 **Generate & Save Interactive Topic Visualization**
try:
    vis = pyLDAvis.gensim_models.prepare(lda_model, corpus, dictionary)

    # **Ensure correct path**
    pages_dir = os.path.join(os.getcwd(), "pages")
    os.makedirs(pages_dir, exist_ok=True)

# ✅ Save visualization inside "pages/"
    vis_path = os.path.join(pages_dir, "lda_visualization.html")
    # **Save the visualization**
    pyLDAvis.save_html(vis, vis_path)

    if os.path.exists(vis_path):
        print(f"✅ Interactive visualization saved at: {vis_path}")
    else:
        print("❌ Error: Visualization file was not created.")

except Exception as e:
    print(f"❌ Error generating visualization: {str(e)}")
