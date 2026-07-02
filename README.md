# Multilingual Video Transcription & Categorisation

My master's thesis project (SRH Hochschule Heidelberg, M.Sc. Applied Data Science & Analytics — final grade 1.8): an end-to-end pipeline that takes a raw video, transcribes it in whatever language it's spoken in, and runs a full NLP analysis on top — named entities, summary, keywords, topics, and topic classification — all through a Streamlit UI.

## Why I built this

Most transcription demos stop at "call Whisper, print the text." The thesis question was different: once you have a transcript, what can you actually *do* with it at scale, and how much of that pipeline can run efficiently on a CPU instead of assuming everyone has a GPU? That constraint shaped almost every choice below — from switching to CTranslate2 for inference to keeping every downstream NLP step in lightweight, swappable scripts rather than one monolithic model call.

## Pipeline

```
video upload (Streamlit)
        │
        ▼
transcribe_video.py   ──► faster-whisper (CTranslate2) — language auto-detect,
        │                  transcribe or translate-to-English depending on
        │                  detected language
        ▼
   transcription.txt
        │
        ▼
preprocess.py  ──► lowercase, strip numbers/punctuation, tokenize, remove
        │           stopwords (keeping negations), lemmatize with spaCy
        ▼
   cleaned_transcription.txt
        │
        ├──► named_entity_recognition.py  ──► spaCy transformer NER
        ├──► summarization.py             ──► BART-large-CNN (chunked for long transcripts)
        ├──► keyword_extraction.py        ──► YAKE
        ├──► topic_modeling.py            ──► LDA (gensim) + interactive pyLDAvis visualisation
        └──► text_classification.py       ──► SBERT zero-shot topic classification
```

`evaluate_transcription.py` and `compare_asr_models.py` sit alongside the main pipeline as evaluation tooling — WER/CER scoring against a reference transcript using `jiwer`.

## What each piece does, and why it's built that way

**Transcription (`transcribe_video.py`)** — Uses `faster-whisper`, which runs Whisper through a CTranslate2 backend instead of the stock PyTorch implementation. On CPU this is a meaningful speed difference, which mattered for a thesis that needed to process video across 90+ languages without GPU access. The script detects the spoken language first, then decides whether to transcribe in-language or translate straight to English depending on what's detected.

**Preprocessing (`preprocess.py`)** — Standard NLP cleanup, with one deliberate choice: negations ("not", "no") are kept out of the stopword list, because stripping them silently flips the meaning of a sentence for anything downstream that reads sentiment or intent from the cleaned text.

**Named entity recognition (`named_entity_recognition.py`)** — spaCy's transformer pipeline (`en_core_web_trf`) for higher accuracy than the default small model, since entity extraction quality directly affects how useful the categorisation results are.

**Summarization (`summarization.py`)** — BART-large-CNN, with the transcript chunked to stay under the model's input limit and the chunk summaries concatenated. Straightforward, but necessary — most video transcripts exceed a single BART context window.

**Keyword extraction (`keyword_extraction.py`)** — YAKE, an unsupervised statistical method, so no training data or API calls are needed to get a reasonable keyword list.

**Topic modeling (`topic_modeling.py`)** — Classic LDA via gensim, with a custom stopword list tuned against the kind of filler words that showed up repeatedly in spoken (rather than written) transcripts. Outputs both a plain-text topic list and an interactive `pyLDAvis` visualisation.

**Classification (`text_classification.py`)** — This is the more interesting piece: rather than training a supervised classifier (which would need labeled video data across dozens of categories), it does zero-shot classification. Each of ~40 candidate categories has a short description; SBERT embeds the transcript and every category description, and the transcript is scored against each category by cosine similarity. A dynamic confidence threshold (scaled to the top score, bounded between 30–50%) decides which categories actually get returned, so a video doesn't get force-fit into a category it barely matches. The transcript itself is first narrowed to its most semantically relevant sentences before embedding, so long transcripts aren't diluted by low-signal sections.

**Dashboard (`app.py`)** — Orchestrates the whole pipeline as subprocess calls from a Streamlit UI, with a live transcription tab and a classification tab that shows named entities, summary, keywords, an interactive topic visualisation, and classification confidence scores as a bar chart.

## Results

From the thesis evaluation (see thesis document for the full methodology and evaluation set):
- **Word Error Rate reduced from 19.8% → 14.3%** across 90+ languages, through preprocessing and model tuning
- **3.4× faster CPU inference** after converting Whisper to CTranslate2 format
- **91% macro-F1** on semantic video categorisation

The evaluation scripts in this repo (`evaluate_transcription.py`, `compare_asr_models.py`) are the WER/CER tooling used for that measurement, run against the thesis's labeled evaluation set — that labeled set isn't included here, so running these scripts as-is will only score whatever reference/prediction pair you provide.

## Setup

Requires `ffmpeg` on your system PATH for audio extraction.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_trf
streamlit run app.py
```

Upload a video in the sidebar, run transcription, then run classification. Each pipeline stage writes its output to a plain text/JSON file that the next stage and the dashboard both read from.

## Project structure

```
.
├── app.py                        # Streamlit dashboard — orchestrates the pipeline
├── transcribe_video.py            # faster-whisper (CTranslate2) transcription
├── preprocess.py                   # Cleaning, tokenization, lemmatization
├── named_entity_recognition.py      # spaCy transformer NER
├── summarization.py                # BART-large-CNN summarization
├── keyword_extraction.py            # YAKE keyword extraction
├── topic_modeling.py               # LDA + pyLDAvis
├── text_classification.py           # SBERT zero-shot classification
├── evaluate_transcription.py        # WER/CER scoring (jiwer)
├── compare_asr_models.py           # WER/CER comparison across ASR outputs
└── requirements.txt
```

## Known limitations

- `en_core_web_sm` (preprocessing) and `en_core_web_trf` (NER) are two different spaCy models — that's intentional (the small model is enough for lemmatization, the transformer model is worth the extra weight for entity accuracy), but it does mean both need to be downloaded.
- The classification category list is hand-authored, not learned — extending it to new domains means writing new category descriptions, not retraining anything.
- The pipeline stages communicate through flat files in the working directory rather than a shared object or database, which keeps each script independently runnable but means the dashboard has to know every filename by convention.

## License

MIT
