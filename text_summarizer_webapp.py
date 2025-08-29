import streamlit as st
from transformers import pipeline

# Load summarization model
@st.cache_resource
def load_model():
    return pipeline(
        "summarization",
        model="facebook/bart-large-cnn",
        device=-1
    )

summarizer = load_model()

st.title("AI Text Summarizer Web App")
st.write("Type text below and click 'Summarize'. Minimum 100 words required.")

# Session state to store text
if 'text_input' not in st.session_state:
    st.session_state.text_input = ""

# Function to count words
def word_count(text):
    return len(text.split())

# Text area with dynamic height
text_input = st.text_area(
    "Enter text:",
    value=st.session_state.text_input,
    height=200,
    key="text_input"
)

# Update word count dynamically
count = word_count(text_input)
st.write(f"📝 Word count: {count}")

# Summarize button
if st.button("Summarize"):
    if count < 100:
        st.warning("⚠️ Text must be at least 100 words. Please enter more content.")
        st.stop()  # Stops execution and returns to input
    else:
        with st.spinner("Generating summary..."):
            summary_list = summarizer(
                text_input,
                max_length=50,
                min_length=20,
                do_sample=False
            )
            summary = summary_list[0]['summary_text']
        st.success("Done!")
        st.write("### Summary:")
        st.write(summary)

        # Save summaries to file
        with open("summaries.txt", "a", encoding="utf-8") as f:
            f.write("Original Text:\n")
            f.write(text_input + "\n")
            f.write("Summary:\n")
            f.write(summary + "\n")
            f.write("-" * 50 + "\n")

# Exit button
if st.button("Exit"):
    st.write("👋 Thank you for using the AI Text Summarizer! Goodbye!")
    st.stop()
