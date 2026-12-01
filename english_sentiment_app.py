import streamlit as st
from transformers import pipeline

#load sentiment analysis model
@st.cache_resource
def load_model():
  return pipeline('sentiment-analysis')

st.title('Sentiment Analysis Application')

text = st.text_area("Enter a Text To Analyze....")

if st.button('Analyze Text'):
  if text:
    model = load_model()
    #perform sentiment analysis
    result = model(text)[0]
    label = result['label']
    score = result['score']

    st.write(f'Sentiment Label: {label}')
    st.write(f'Sentiment Score : {score}')
  else:
    st.write('Please Enter a Text to Analyze')

#py -m streamlit run sentiment_analysis.py