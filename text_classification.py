"""
Zero-shot video topic classification using SBERT sentence embeddings.

Rather than training a classifier, this scores the transcript against a fixed
set of category descriptions using cosine similarity in embedding space —
useful when you don't have labeled training data for every possible topic.
"""

from sentence_transformers import SentenceTransformer, util
import torch
import json
import textwrap
import re

# ✅ Load SBERT model (Higher accuracy model)
model = SentenceTransformer("paraphrase-mpnet-base-v2")

# ✅ Load transcript
try:
    with open("transcription.txt", "r", encoding="utf-8") as f:
        text = f.read().strip()
except FileNotFoundError:
    print("❌ Error: Transcription file not found!")
    exit()

# Category definitions — each maps a label to a short description used for zero-shot similarity matching

categories = {
    # 🌍 News & Current Affairs
    "News": "Breaking news, journalism, political reports, current events, investigative journalism, global affairs, headlines",
    "Politics": "Government policies, elections, global politics, debates, international relations, lawmaking, political analysis",
    
    # 🏆 Sports & Physical Activities
    "Sports": "Football, basketball, cricket, matches, team sports, player analysis, Olympics, fitness competitions, MMA, extreme sports",
    "Extreme Sports": "Skydiving, parkour, skateboarding, mountain climbing, BMX, snowboarding, surfing",
    
    # 🎓 Education & Learning
    "Education": "Lectures, academic learning, online courses, university topics, study techniques, higher education, research papers",
    "Language Learning": "Learning new languages, pronunciation, grammar, vocabulary, conversation skills, linguistics, multilingualism",
    "Exam Preparation": "IELTS, TOEFL, GRE, GMAT, SAT, test strategies, speaking and writing practice, test-taking tips",
    
    # 📺 Entertainment & Media
    "Entertainment": "Movies, music, TV shows, stand-up comedy, pop culture, celebrity news, film analysis, streaming platforms",
    "Gaming": "Game reviews, walkthroughs, playthroughs, gaming industry news, esports, game development, live streams",
    "Public Speaking": "Presentation skills, confidence building, storytelling, communication strategies, speechwriting, rhetoric",
    
    # 💻 Technology & Science
    "Technology": "Artificial intelligence, cybersecurity, programming, software, digital devices, machine learning, blockchain, innovation",
    "Business Intelligence": "Data analysis, Power BI, Tableau, dashboards, forecasting, business insights, data visualization",
    "Engineering & Robotics": "Mechanical, electrical, civil engineering, robotics, automation, IoT, industrial tech",
    "Science": "Physics, chemistry, biology, space research, scientific discoveries, quantum mechanics, neuroscience, medical advancements",
    
    # 📈 Business, Finance & Marketing
    "Business & Finance": "Stock market, economy, entrepreneurship, startups, financial planning, investments, wealth management",
    "Marketing & Branding": "Digital marketing, SEO, social media strategies, brand building, advertising, content marketing",
    # 📱 Mobiles, Laptops & Gadgets
    "Mobiles & Laptops": "Mobile phones, smartphones, laptops, tablets, gadget reviews, unboxings, product launches, device comparisons, hardware specifications, Android, iOS, Windows laptops, MacBooks, ultrabooks, gaming laptops, mobile accessories, phone cameras, battery life, software updates, tech tips, troubleshooting guides, smartphone photography, laptop performance benchmarks, device setup tutorials",
    "Gadgets & Accessories": "Smartwatches, fitness trackers, wireless earbuds, chargers, power banks, phone cases, laptop bags, screen protectors, styluses, headphones, gaming accessories, tech gear reviews, gadget unboxings, latest technology gadgets",

    # ✈️ Travel & Lifestyle
    "Travel & Tourism": "Travel destinations, cultural experiences, vacation planning, tourist attractions, travel vlogging, backpacking",
    "Lifestyle": "Personal development, fashion, home improvement, relationships, self-care, minimalism, productivity hacks",
    
    # 🏥 Health & Wellness
    "Health & Fitness": "Workouts, diet plans, mental health, well-being, disease prevention, supplements, meditation",
    "Nutrition & Diet": "Healthy eating, weight loss, meal planning, intermittent fasting, keto, vegan diet",
    
    # 🛠️ Creativity & Hobbies
    "Food & Cooking": "Recipes, baking, restaurant reviews, culinary techniques, cooking tips, gourmet food, food science",
    "DIY & Crafts": "Woodworking, handmade projects, home decor, craft tutorials, sewing, knitting, upcycling",
    "Survival & Bushcraft": "Camping, wilderness survival, prepping, outdoor skills, emergency preparedness, homesteading",
    
    # 🎨 Arts & Humanities
    "Photography & Videography": "Camera techniques, filmmaking, editing, lighting, cinematography, vlogging",
    "Art & Design": "Drawing, painting, digital art, graphic design, animation, 3D modeling",
    "Music & Production": "Music theory, composition, singing, instruments, music production, sound design",
    
    # 🚗 Automobiles & Engineering
    "Automobile Industry": "Car reviews, motorcycles, electric vehicles, racing, car modifications, mechanical engineering",
    "Aerospace & Aviation": "Aircraft design, space exploration, drones, flight simulations, NASA, rocket science",
    
    # 🏡 Home & Family
    "Parenting & Childcare": "Pregnancy, raising kids, homeschooling, family life, child psychology",
    "Pets & Animal Care": "Dog training, pet care, wildlife, animal rescue, exotic pets, veterinary advice",
    
    # 🏛️ History & Culture
    "History & Archaeology": "Ancient civilizations, historical events, archaeological discoveries, world history",
    "Culture & Society": "Sociology, philosophy, cultural studies, anthropology, social movements, ethics",
    
    # 🚀 Self-Improvement & Career
    "Self-Improvement": "Motivation, productivity, habits, life coaching, goal setting, mental resilience",
    "Career Development": "Job searching, resume writing, interview tips, workplace skills, freelancing",
    
    # 🔮 Miscellaneous Topics
    "Mystery & Conspiracies": "UFOs, unsolved mysteries, conspiracy theories, secret societies, paranormal",
    "Psychology & Mindset": "Behavioral science, emotional intelligence, cognitive psychology, mental health",
}
# ✅ Semantic Sentence Extraction Instead of Keyword Frequency
def extract_relevant_sentences(text, categories, top_k=5):
    sentences = re.split(r'(?<=[.!?]) +', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    if not sentences:
        return text  # fallback to original text if sentence extraction fails

    # Combine all category descriptions for context
    category_text = " ".join(categories.values())

    # Embed sentences & categories
    sentence_embeddings = model.encode(sentences, convert_to_tensor=True)
    category_embedding = model.encode(category_text, convert_to_tensor=True)

    # Compute cosine similarities
    cosine_scores = util.cos_sim(sentence_embeddings, category_embedding)

    # Get top-k relevant sentences
    top_results = torch.topk(cosine_scores.squeeze(), k=min(top_k, len(sentences)))

    selected_sentences = [sentences[idx] for idx in top_results.indices]
    
    return " ".join(selected_sentences)

# ✅ Filter Transcript Dynamically (Semantic)
filtered_text = extract_relevant_sentences(text, categories, top_k=8)

# ✅ Process Long Transcripts in Chunks (Optional)
chunk_size = 512
chunks = textwrap.wrap(filtered_text, chunk_size)

# ✅ Embed and Pool Chunks
chunk_embeddings = torch.stack([model.encode(chunk, convert_to_tensor=True) for chunk in chunks])
text_embedding = torch.mean(chunk_embeddings, dim=0)

# ✅ Embed Categories Once
category_embeddings = {
    key: model.encode(value, convert_to_tensor=True)
    for key, value in categories.items()
}

# ✅ Calculate Similarities
similarities = {
    key: float(util.cos_sim(text_embedding, embedding))
    for key, embedding in category_embeddings.items()
}

# ✅ Normalize Similarities Between 0 and 1 (Optional)
from sklearn.preprocessing import minmax_scale

similarity_values = list(similarities.values())
normalized_values = minmax_scale(similarity_values)
similarities = dict(zip(similarities.keys(), normalized_values))

# ✅ Sort & Threshold
sorted_categories = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
top_categories = sorted_categories[:5]
highest_score = top_categories[0][1]

# ✅ Dynamic Threshold Logic
confidence_threshold = max(0.30, min(0.50, highest_score * 0.75))

# ✅ Filter Categories Above Threshold
filtered_categories = {
    key: score
    for key, score in similarities.items()
    if score > confidence_threshold
}

# ✅ Fallback if None Passes Threshold
if not filtered_categories:
    filtered_categories = {top_categories[0][0]: top_categories[0][1]}
    print("\n⚠ No category met the dynamic threshold. Returning best available match.")

# ✅ Sorted Categories for Display
sorted_filtered = sorted(filtered_categories.items(), key=lambda x: x[1], reverse=True)

# ✅ Save Results to JSON
with open("classification.json", "w", encoding="utf-8") as f:
    json.dump(sorted_filtered, f, indent=4)

# ✅ Print Results
print(f"\n✅ Classification Complete! (Threshold: {confidence_threshold:.2%}) Top categories:")
for label, score in sorted_filtered:
    print(f"📌 {label}: {score:.2%}")

print("\n📂 Full results saved in 'classification.json'.")
