import streamlit as st
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset
import numpy as np

st.set_page_config(page_title="BERT Sentiment App", layout="wide")

st.title("🤖 BERT Sentiment Analysis App")


MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

label_map = {
    0: "Negative",
    1: "Positive"
}


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    return tokenizer, model


tokenizer, model = load_model()

st.success("Sentiment model loaded successfully ✅")

tab1, tab2, tab3 = st.tabs([
    "Tokenization",
    "Inference",
    "Fine-tuning Demo"
])


# =========================
# Tokenization
# =========================
with tab1:
    st.header("1. Tokenization")

    text = st.text_area(
        "Enter text",
        "BERT is a powerful model for NLP tasks."
    )

    max_length = st.slider("Max length", 8, 128, 32)

    if st.button("Tokenize"):
        tokens = tokenizer.tokenize(text)

        encoded = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        st.subheader("Tokens")
        st.write(tokens)

        st.subheader("Token IDs")
        st.write(encoded["input_ids"][0].tolist())

        st.subheader("Attention Mask")
        st.write(encoded["attention_mask"][0].tolist())


# =========================
# Inference
# =========================
with tab2:
    st.header("2. Sentiment Prediction")

    input_text = st.text_area(
        "Enter text for prediction",
        "I hate this food"
    )

    if st.button("Predict"):
        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            padding=True
        )

        model.eval()

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][prediction].item()

        st.subheader("Prediction")

        if prediction == 1:
            st.success(f"Positive ✅ — Confidence: {confidence:.2%}")
        else:
            st.error(f"Negative ❌ — Confidence: {confidence:.2%}")

        st.subheader("Probabilities")
        st.write({
            "Negative": float(probabilities[0][0]),
            "Positive": float(probabilities[0][1])
        })

        st.subheader("Logits")
        st.write(logits)


# =========================
# Fine-tuning Demo
# =========================
with tab3:
    st.header("3. Fine-tuning Demo")

    st.warning(
        "This is only a small demo. For real fine-tuning, use a larger dataset."
    )

    data = {
        "text": [
            "I love this product!",
            "This is terrible",
            "Amazing experience",
            "Worst service ever",
            "I really enjoyed this",
            "I hate this food",
            "The movie was great",
            "The service was awful"
        ],
        "label": [1, 0, 1, 0, 1, 0, 1, 0]
    }

    st.dataframe(data)

    epochs = st.number_input("Epochs", min_value=1, max_value=10, value=2)
    batch_size = st.number_input("Batch size", min_value=1, max_value=8, value=2)
    learning_rate = st.number_input(
        "Learning rate",
        min_value=0.000001,
        max_value=0.001,
        value=0.00002,
        format="%.6f"
    )

    def preprocess(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=64
        )

    if st.button("Start Fine-tuning"):
        with st.spinner("Training..."):
            train_dataset = Dataset.from_dict(data)

            train_dataset = train_dataset.map(preprocess, batched=True)
            train_dataset = train_dataset.rename_column("label", "labels")

            train_dataset.set_format(
                type="torch",
                columns=["input_ids", "attention_mask", "labels"]
            )

            training_args = TrainingArguments(
                output_dir="./results",
                learning_rate=learning_rate,
                per_device_train_batch_size=batch_size,
                num_train_epochs=epochs,
                logging_dir="./logs",
                logging_steps=1,
                report_to="none",
                save_strategy="no"
            )

            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset
            )

            trainer.train()

        st.success("Fine-tuning completed ✅")
        st.info("Now go to the Inference tab and test again.")