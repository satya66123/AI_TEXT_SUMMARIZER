import streamlit as st
import time
from transformers import pipeline

# ------------------- Page Config ----------------
st.set_page_config(
    page_title="My AI Summarizer",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="auto"
)

# ------------------- Load summarization model -------------------
@st.cache_resource
def load_model():
    return pipeline(
        "summarization",
        model="facebook/bart-large-cnn",
        device=-1  # CPU
    )

summarizer = load_model()

# ------------------- Session State -------------------
if 'current_step' not in st.session_state:
    st.session_state.current_step = "greeting"
if 'user_reply' not in st.session_state:
    st.session_state.user_reply = ""
if 'text_input_value' not in st.session_state:
    st.session_state.text_input_value = ""

# ------------------- Exit function -------------------
def exit_to_step1():
    st.session_state.current_step = "greeting"
    st.session_state.user_reply = ""
    st.session_state.text_input_value = ""

# ------------------- Step 1: Enter Your Name -------------------
if st.session_state.current_step == "greeting":
    st.title("Welcome to AI Text Summarizer")
    st.subheader("Step 1: Enter Your Name")
    with st.form("greeting_form"):
        user_input = st.text_input(
            "👋 Please type your name to continue:",
            placeholder="Type your name here"
        )
        submitted = st.form_submit_button("Continue")
        if submitted:
            if user_input.strip() != "" and len(user_input.strip()) >= 3:
                st.session_state.user_reply = user_input
                st.session_state.current_step = "summarizer"
                st.rerun()
            else:
                st.markdown("<p style='color:red;'>⚠️ Name must be at least 3 characters.</p>", unsafe_allow_html=True)

# ------------------- Step 2: Text Summarization -------------------
if st.session_state.current_step == "summarizer":
    st.title("AI Text Summarizer")
    st.subheader(f"Welcome {st.session_state.user_reply}!")
    st.write("Step 2: Enter your text to summarize. Minimum 100 words required.")

    # ---------------- Dynamic Text Area ----------------
    def dynamic_height(text):
        lines = max(5, text.count("\n") + 3)
        return lines * 25

    height = dynamic_height(st.session_state.text_input_value)
    text_input_value = st.text_area(
        "Enter text:",
        value=st.session_state.text_input_value,
        height=height,
        placeholder="Paste or type your text here...",
        key="summary_text"
    )
    st.session_state.text_input_value = text_input_value

    # ---------------- Word Count ----------------
    words = text_input_value.split()
    count = len(text_input_value.split())
    st.write(f"📝 Word count: {count}")
    if count < 100:
        st.markdown("<p style='color:red;'>⚠️ Text must be at least 100 words.</p>", unsafe_allow_html=True)
    else:
        st.markdown("<p style='color:green;'>✅ Text is at least 100 words.</p>", unsafe_allow_html=True)

    # ---------------- Summarize Button ----------------
    if st.button("Summarize"):
        placeholder = st.empty()
        if count < 100:
            st.markdown("<p style='color:red;'>⚠️ Text must be at least 100 words.</p>", unsafe_allow_html=True)
        else:
            # Meaningfulness check
            if len(set(words)) < 20:
                st.error("❌ Text does not seem meaningful. Please enter coherent text.")
            else:
                # Animated dots placeholder
                placeholder = st.empty()
                message = "Generating summary"
                for i in range(6):  # animation loop
                    dots = "." * ((i % 3) + 1)
                    placeholder.text(f"{message}{dots}")
                    time.sleep(0.5)

            # Generate summary
            summary_list = summarizer(
                text_input_value,
                max_length=150,
                min_length=80,
                do_sample=True,
                top_p=0.9,
                temperature=0.7
            )
            summary = summary_list[0]['summary_text'].strip()
            if not summary.endswith('.'):
                summary += '.'

            # Replace placeholder with final summary
            placeholder.empty()
            st.success("✅ Summary Generated Successfully!")
            st.write("### Summary:")
            st.write(summary)

            # Save summary to file
            with open("summaries.txt", "a", encoding="utf-8") as f:
                f.write("Original Text:\n")
                f.write(text_input_value + "\n")
                f.write("Summary:\n")
                f.write(summary + "\n")
                f.write("-" * 50 + "\n")

    # ---------------- Exit Button ----------------
    st.button("Exit", on_click=exit_to_step1)
