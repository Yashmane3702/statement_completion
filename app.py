import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------
# Page Config
# -----------------------
st.set_page_config(
    page_title="LSTM Text Classifier",
    page_icon="🤖",
    layout="wide"
)

# -----------------------
# Load Files
# -----------------------
@st.cache_resource
def load_assets():
    model = load_model("lstm_model.h5")

    with open("tokenizer.pickle", "rb") as f:
        tokenizer = pickle.load(f)

    with open("max_len.pickle", "rb") as f:
        max_len = pickle.load(f)

    return model, tokenizer, max_len

model, tokenizer, max_len = load_assets()

# -----------------------
# Header
# -----------------------
st.title("🤖 LSTM Text Classification System")
st.markdown(
    "Analyze text using a trained Deep Learning LSTM model."
)

# -----------------------
# Input Area
# -----------------------
text = st.text_area(
    "Enter Text",
    height=200,
    placeholder="Type or paste your text here..."
)

# -----------------------
# Predict Function
# -----------------------
def preprocess(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(
        seq,
        maxlen=max_len,
        padding="post",
        truncating="post"
    )
    return padded

# -----------------------
# Prediction
# -----------------------
if st.button("Predict", use_container_width=True):

    if text.strip() == "":
        st.warning("Please enter some text.")
    else:

        processed_text = preprocess(text)

        prediction = model.predict(processed_text)

        st.subheader("Prediction Result")

        # Binary Classification
        if prediction.shape[1] == 1:

            score = float(prediction[0][0])

            label = "Positive" if score > 0.5 else "Negative"

            st.success(f"Prediction: {label}")

            st.progress(score if score > 0.5 else 1-score)

            st.write(f"Confidence: {max(score, 1-score):.2%}")

        # Multi-Class Classification
        else:

            class_id = np.argmax(prediction)

            confidence = prediction[0][class_id]

            st.success(f"Predicted Class: {class_id}")

            st.write(f"Confidence: {confidence:.2%}")

            st.bar_chart(prediction[0])

# -----------------------
# Footer
# -----------------------
st.markdown("---")
st.caption("Powered by TensorFlow, Keras & Streamlit")