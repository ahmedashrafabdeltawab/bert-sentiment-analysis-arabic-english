# 🤖 BERT Sentiment Analysis: English & Arabic

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗%20Transformers-FFD21E)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

Transformer-based **sentiment analysis** for **English** (DistilBERT fine-tuned on SST-2) and **Arabic** (AraBERT). It ships with an interactive Streamlit "BERT lab" that shows tokenization, inference and a live fine-tuning demo.

## Components

| File | Description |
|---|---|
| `bert_sentiment_lab_app.py` | Streamlit app with three tabs: **(1) Tokenization:** inspect WordPiece tokens, input IDs and attention masks at a chosen max length. **(2) Inference:** sentiment label + confidence from `distilbert-base-uncased-finetuned-sst-2-english`. **(3) Fine-tuning demo:** build a small labeled dataset in the UI and fine-tune with the 🤗 `Trainer` API |
| `english_sentiment_app.py` | Minimal Streamlit app around the 🤗 `sentiment-analysis` pipeline |
| `arabic_sentiment_arabert.ipynb` | Arabic sentiment classification with `PRAli22/AraBert-Arabic-Sentiment-Analysis` (AraBERT) on sample sentences |

## Run

```bash
pip install -r requirements.txt
streamlit run bert_sentiment_lab_app.py
streamlit run english_sentiment_app.py
```

## Concepts demonstrated

Subword tokenization · attention masks · padding/truncation · sequence-classification heads · `Trainer` / `TrainingArguments` fine-tuning · multilingual sentiment (Arabic via AraBERT)

## Authors

**Ahmed Ashraf AbdelTawab** and **Nouran Mahmoud**: team project (Arabic notebook and the BERT lab app were built jointly).
[LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299)

MIT License.
