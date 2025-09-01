import streamlit as st
from huggingface_hub import InferenceClient
from datetime import datetime

# ------------------ Custom CSS & Animations ------------------ #
st.markdown(
    """
    <style>
    body {
        background: linear-gradient(-45deg, #e3f2fd, #bbdefb, #90caf9, #64b5f6);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
    }

    @keyframes gradientBG {
        0% {background-position: 0% 50%;}
        50% {background-position: 100% 50%;}
        100% {background-position: 0% 50%;}
    }

    .chat-bubble {
        padding: 12px 16px;
        border-radius: 15px;
        margin: 8px 0;
        max-width: 75%;
        word-wrap: break-word;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
        font-size: 15px;
        opacity: 0;
        animation: fadeIn 0.6s forwards;
    }

    @keyframes fadeIn {
        from {opacity: 0; transform: translateY(10px);}
        to {opacity: 1; transform: translateY(0);}
    }

    .user-bubble {
        background: #a5d6a7;
        margin-left: auto;
        text-align: right;
    }

    .assistant-bubble {
        background: #eeeeee;
        margin-right: auto;
        text-align: left;
    }

    .chat-meta {
        font-size: 11px;
        color: gray;
        margin-top: 3px;
    }

    .banner {
        text-align: center;
        margin-bottom: 20px;
    }

    .banner img {
        max-width: 180px;
        border-radius: 50%;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        animation: float 4s ease-in-out infinite;
    }

    @keyframes float {
        0% {transform: translateY(0px);}
        50% {transform: translateY(-10px);}
        100% {transform: translateY(0px);}
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------ Session State ------------------ #
if "messages" not in st.session_state:
    st.session_state.messages = []
if "client" not in st.session_state:
    st.session_state.client = None

# ------------------ Sidebar ------------------ #
with st.sidebar:
    st.title("⚙️ Settings")
    model_choice = st.selectbox(
        "Choose Model:",
        ["HuggingFaceH4/zephyr-7b-alpha", "mistralai/Mistral-7B-Instruct-v0.2"]
    )
    token_input = st.text_input("Enter Hugging Face Token", type="password")

    if token_input:
        st.session_state.client = InferenceClient(model=model_choice, token=token_input)

# ------------------ Header with Banner ------------------ #
st.markdown(
    """
    <div class="banner">
        <img src="https://huggingface.co/front/assets/huggingface_logo-noborder.svg" alt="Bot Logo"/>
        <h2>💬 Hugging Face AI Chatbot</h2>
        <p>Talk with a powerful LLM hosted on Hugging Face 🚀</p>
    </div>
    """,
    unsafe_allow_html=True
)

# ------------------ Input Form ------------------ #
with st.form(key="chat_form", clear_on_submit=True):
    user_input = st.text_input("Type your message here...")
    submitted = st.form_submit_button("✨ Send")

if submitted and user_input and st.session_state.client:
    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

    # Prepare messages for API
    messages_payload = [{"role": "system", "content": "You are a helpful assistant."}] + [
        {"role": msg["role"], "content": msg["content"]} for msg in st.session_state.messages
    ]

    # Get response
    with st.spinner("🤔 Thinking..."):
        response = st.session_state.client.chat_completion(messages=messages_payload)
        reply = response.choices[0].message.content.strip()

    # Add assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": reply,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

# ------------------ Display Chat ------------------ #
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f"""
            <div class="chat-bubble user-bubble">
                {msg['content']}
                <div class="chat-meta">🧑 You • {msg['timestamp']}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div class="chat-bubble assistant-bubble">
                {msg['content']}
                <div class="chat-meta">🤖 Assistant • {msg['timestamp']}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

# ------------------ Chat Controls ------------------ #
col1, col2 = st.columns(2)

with col1:
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []

with col2:
    if st.session_state.messages:
        chat_log = "\n".join(
            f"{msg['timestamp']} - {msg['role'].capitalize()}: {msg['content']}"
            for msg in st.session_state.messages
        )
        st.download_button("📄 Export Chat", chat_log, file_name="chat_history.txt")
