import os
from dotenv import load_dotenv
import streamlit as st
from langchain_groq import ChatGroq


# -----------------------------
# Load Environment Variables
# -----------------------------
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")


# -----------------------------
# Streamlit Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="centered"
)


# -----------------------------
# Title
# -----------------------------
st.title("🤖 AI Chatbot using LangChain + Groq")
st.caption("Powered by Llama 3.3 + Groq API")


# -----------------------------
# Check API Key
# -----------------------------
if not api_key:
    st.error(
        "❌ GROQ_API_KEY not found.\n\n"
        "Create a .env file and add:\n\n"
        "GROQ_API_KEY=your_api_key_here"
    )
    st.stop()


# -----------------------------
# Sidebar Settings
# -----------------------------
st.sidebar.header("⚙️ Settings")

temperature = st.sidebar.slider(
    "Response Creativity",
    min_value=0.0,
    max_value=1.0,
    value=0.2,
    step=0.1
)


# -----------------------------
# Initialize Groq Model
# -----------------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=temperature,
    api_key=api_key
)


# -----------------------------
# Chat History
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display Previous Messages
for role, message in st.session_state.messages:
    with st.chat_message(role):
        st.markdown(message)


# -----------------------------
# User Input
# -----------------------------
prompt = st.chat_input(
    "Ask me anything..."
)


if prompt:

    # Store user message
    st.session_state.messages.append(
        ("user", prompt)
    )


    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)


    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                response = llm.invoke(prompt)

                answer = response.content

                st.markdown(answer)

            except Exception as e:
                answer = f"❌ Error: {str(e)}"
                st.error(answer)


    # Store AI response
    st.session_state.messages.append(
        ("assistant", answer)
    )