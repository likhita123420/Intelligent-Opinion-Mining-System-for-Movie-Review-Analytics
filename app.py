
import streamlit as st
import tensorflow as tf
import pickle
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ----------------------------------
# Page Configuration
# ----------------------------------

st.set_page_config(
    page_title="IMDB Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

# ----------------------------------
# Load Model
# ----------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "imdb_glove_bigru_new.keras"
    )

model = load_model()

# ----------------------------------
# Load Tokenizer
# ----------------------------------

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_LEN = 300

# ----------------------------------
# Text Cleaning Function
# ----------------------------------

def clean_text(text):

    text = text.lower()

    text = re.sub(r"<.*?>", "", text)

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"[^a-zA-Z\s]", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()

# ----------------------------------
# Prediction Function
# ----------------------------------

def predict_sentiment(review):

    review = clean_text(review)

    seq = tokenizer.texts_to_sequences([review])

    padded = pad_sequences(
        seq,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    prob = model.predict(
        padded,
        verbose=0
    )[0][0]

    positive_prob = float(prob * 100)
    negative_prob = float((1 - prob) * 100)

    if prob >= 0.5:
        sentiment = "Positive 😊"
        confidence = positive_prob
    else:
        sentiment = "Negative 😞"
        confidence = negative_prob

    return (
        sentiment,
        confidence,
        positive_prob,
        negative_prob
    )

# ----------------------------------
# UI
# ----------------------------------

st.title("🎬 IMDB Sentiment Analysis")

st.markdown("""
### Deep Learning-Based Opinion Mining System

This application uses:

- GloVe Word Embeddings
- Bidirectional GRU Network
- IMDB Movie Review Dataset

to classify reviews as Positive or Negative.
""")

review = st.text_area(
    "Enter a Movie Review",
    height=200
)

if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:

        (
            sentiment,
            confidence,
            positive_prob,
            negative_prob
        ) = predict_sentiment(review)

        st.subheader("Prediction")

        if "Positive" in sentiment:
            st.success(sentiment)
        else:
            st.error(sentiment)

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        st.progress(float(confidence) / 100)

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Positive Probability",
                f"{positive_prob:.2f}%"
            )

        with col2:
            st.metric(
                "Negative Probability",
                f"{negative_prob:.2f}%"
            )

        st.markdown("---")

        st.write("### Probability Distribution")

        st.write(
            f"🟢 Positive: {positive_prob:.2f}%"
        )

        st.write(
            f"🔴 Negative: {negative_prob:.2f}%"
        )

