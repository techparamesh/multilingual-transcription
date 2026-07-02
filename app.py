import streamlit as st
import subprocess
import sys
import os
import time
import json
import matplotlib.pyplot as plt
# Set Page Config
st.set_page_config(page_title="🎬 Video Transcription & Categorization", layout="wide")

# 🔹 **Initialize Session State**
if "transcription_done" not in st.session_state:
    st.session_state["transcription_done"] = False
if "classification_done" not in st.session_state:
    st.session_state["classification_done"] = False

# Sidebar - Upload Video File
st.sidebar.title("📂 Upload Video")
uploaded_file = st.sidebar.file_uploader("Upload a Video File", type=["mp4", "mov", "avi"])

if uploaded_file:
    video_path = os.path.join("uploaded_video.mp4")
    with open(video_path, "wb") as f:
        f.write(uploaded_file.read())

    st.sidebar.video(video_path)
    st.sidebar.success("✅ Video uploaded successfully!")

# 🔹 Add "Delete All Output Files" Button
st.sidebar.subheader("🗑 Cleanup Output Files")
if st.sidebar.button("🗑 Delete All Output Files", use_container_width=True):
    output_files = [
        "transcription.txt", "cleaned_transcription.txt", "named_entities.txt","classification.json",
        "summary.txt", "keywords.txt", "topics.txt", "audio.mp3","lda_visualization.html","language.txt",
        "classification.txt", "reference_transcription.txt", "uploaded_video.mp4"
    ]
    
    deleted_files = []
    for file in output_files:
        if os.path.exists(file):
            os.remove(file)
            deleted_files.append(file)

    st.session_state["transcription_done"] = False
    st.session_state["classification_done"] = False
    st.sidebar.success("✅ Deleted: " + ", ".join(deleted_files) if deleted_files else "⚠ No files found to delete.")

# Title & UI
st.markdown("<h1 style='text-align: center;'>🎬 Video Transcription & Categorization</h1>", unsafe_allow_html=True)

# **Main UI Layout**
tab1, tab2 = st.tabs(["📝 Transcription", "📊 Classification"])

# 🔹 **Transcription Tab**
with tab1:
    st.subheader("📜 Generate Video Transcription")

    if st.button("📝 Start Transcription", use_container_width=True):
        with st.spinner("⏳ Transcribing video... Please wait..."):
            time.sleep(2)  # Simulating processing
            subprocess.run([sys.executable, "transcribe_video.py"])
        st.session_state["transcription_done"] = True

    if st.session_state["transcription_done"]:
        try:
            with open("transcription.txt", "r", encoding="utf-8") as f:
                transcription_text = f.read()
            st.success("✅ Transcription complete!")
            st.text_area("📜 Transcription Output", transcription_text, height=250)
        except FileNotFoundError:
            st.error("❌ Transcription file not found!")

# 🔹 **Classification Tab**
with tab2:
    st.subheader("📊 Run Video Classification")

    # Allow users to adjust topic count dynamically
    num_topics = st.slider("🔢 Select Number of Topics", min_value=3, max_value=10, value=5)

    if st.button("📊 Start Classification", use_container_width=True):
        st.info("Running preprocessing & classification tasks...")
        progress_bar = st.progress(0)

        # Task list
        tasks = [
            ("🔄 Preprocessing", "preprocess.py"),
            ("🔍 Named Entity Recognition", "named_entity_recognition.py"),
            ("📄 Summarization", "summarization.py"),
            ("🔑 Keyword Extraction", "keyword_extraction.py"),
            ("📌 Topic Modeling", "topic_modeling.py"),
            ("🧠 Video Classification", "text_classification.py"),
        ]

        # Run each task with progress updates
        for i, (task_name, script) in enumerate(tasks):
            with st.spinner(f"{task_name}... Please wait..."):
                time.sleep(2)  # Simulating processing
                subprocess.run([sys.executable, script])
                progress_bar.progress((i + 1) / len(tasks))
                st.write(f"✅ {task_name} completed.")

        st.session_state["classification_done"] = True
        st.success("✅ Classification Complete!")

    if st.session_state["classification_done"]:
        tab_a, tab_b, tab_c, tab_d, tab_e = st.tabs(["🔍 Named Entities", "📄 Summary", "🔑 Keywords", "📌 Topics", "🧠 Classification"])

        with tab_a:
            try:
                with open("named_entities.txt", "r", encoding="utf-8") as f:
                    ner_text = f.read()
                st.success("✅ Named Entities Extracted!")
                st.text_area("🔍 Named Entities", ner_text, height=200)
            except FileNotFoundError:
                st.error("❌ Named Entities file not found!")

        with tab_b:
            try:
                with open("summary.txt", "r", encoding="utf-8") as f:
                    summary_text = f.read()
                st.success("✅ Summary Generated!")
                st.text_area("📄 Video Summary", summary_text, height=200)
            except FileNotFoundError:
                st.error("❌ Summary file not found!")

        with tab_c:
            try:
                with open("keywords.txt", "r", encoding="utf-8") as f:
                    keywords_text = f.read()
                st.success("✅ Keywords Extracted!")
                st.text_area("🔑 Extracted Keywords", keywords_text, height=100)
            except FileNotFoundError:
                st.error("❌ Keywords file not found!")

        with tab_d:
            try:
                with open("topics.txt", "r", encoding="utf-8") as f:
                    topics_text = f.readlines()
                st.success("✅ Topics Discovered!")

                # Display topics in styled cards
                for topic in topics_text:
                    st.markdown(f"<div style='background-color:#f4f4f4;padding:10px;margin:5px;border-radius:5px;'>{topic}</div>", unsafe_allow_html=True)

                # Ensure visualization file exists before linking
                if os.path.exists("lda_visualization.html"):
                    st.markdown("[📊 View Interactive Topic Visualization](lda_visualization.html)")
                else:
                    st.error("❌ Error: Visualization file not found. Try running topic modeling again.")

            except FileNotFoundError:
                st.error("❌ Topics file not found!")

        with tab_e:
            try:
                with open("classification.json", "r", encoding="utf-8") as f:
                    classification_data = json.load(f)
                
                st.success("✅ Video Classification Complete!")
                
                # Extract categories and scores
                categories, scores = zip(*classification_data)
                
                # Display in a readable format
                st.subheader("🧠 Predicted Video Categories")
                for i, (category, score) in enumerate(zip(categories, scores)):
                    st.write(f"📌 **{category}**: {score:.2%}")

                # ✅ **Plot category scores in a bar chart**
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.barh(categories[::-1], scores[::-1], color='skyblue')  # Reverse order for readability
                ax.set_xlabel("Confidence Score")
                ax.set_title("Video Classification Results")
                st.pyplot(fig)

            except FileNotFoundError:
                st.error("❌ Classification file not found!")