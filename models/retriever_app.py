import sys
import os
import time
from typing import List

# Try to import retriever (expects models/retriever.py to define get_answer)
try:
    from retriever import get_answer
except Exception as e:
    get_answer = None
    import_error = e


# -----------------------------
# Console interactive chatbot
# -----------------------------
def console_chat():
    """Simple interactive console chat loop."""
    if get_answer is None:
        print("ERROR: couldn't import get_answer from retriever.py.\n", import_error)
        return

    print("\n🩺 Medical Retriever Console Chat — type 'exit' or Ctrl+C to quit\n")
    history = []  # short-term memory for console

    while True:
        try:
            q = input("You: ").strip()
            if not q:
                continue
            if q.lower() in ("exit", "quit"):
                print("Goodbye — stay safe!")
                break

            # -----------------------------
            # Memory handling (last 3 turns)
            # -----------------------------
            history.append(q)
            history = history[-3:]
            combined_query = " | ".join(history)

            t0 = time.time()
            ans = get_answer(combined_query, k=5)
            t1 = time.time()

            print(f"\nAssistant (took {t1 - t0:.2f}s):\n{ans}\n")
            history.append(ans)

        except KeyboardInterrupt:
            print("\nInterrupted — exiting.")
            break
        except Exception as e:
            print("Error while getting answer:", e)
            break


# -----------------------------
# Streamlit web UI
# -----------------------------
def run_streamlit_app():
    try:
        import streamlit as st
    except Exception:
        print("Please install streamlit: pip install streamlit")
        raise

    st.set_page_config(page_title="MedQuad RAG Chat", layout="wide")

    # -----------------------------
    # Initialize conversation memory
    # -----------------------------
    if "history" not in st.session_state:
        st.session_state.history = []  # list of (role, text)

    if "user_memory" not in st.session_state:
        st.session_state.user_memory = []  # last user queries only

    # Header
    st.markdown(
        "<div style='display:flex; align-items:center; gap:16px;'>"
        "<img src='https://img.icons8.com/external-filled-outline-icons-maxicons/64/000000/external-medical-analytics-data-filled-outline-filled-outline-icons-maxicons.png' style='height:48px;'>"
        "<h1 style='margin:0'>MedQuad — Medical RAG Chat</h1></div>",
        unsafe_allow_html=True
    )
    st.markdown("---")

    # Sidebar controls
    with st.sidebar:
        st.header("Settings")
        k = st.slider("Top-k retrieval", 1, 20, 5)
        st.caption("Uses FAISS + hybrid retrieval from retriever.py")
        st.caption("Conversation memory: last 3 user turns")

    def add_message(role: str, text: str):
        st.session_state.history.append((role, text))

    # Input area
    with st.form(key="query_form", clear_on_submit=True):
        user_query = st.text_area("Ask a medical question", height=80)
        submit = st.form_submit_button("Send")

    if submit and user_query.strip():
        if get_answer is None:
            st.error(f"Error importing retriever.get_answer: {import_error}")
        else:
            add_message("user", user_query)

            # -----------------------------
            # Update short-term memory
            # -----------------------------
            st.session_state.user_memory.append(user_query)
            st.session_state.user_memory = st.session_state.user_memory[-3:]

            # Combine memory into single query
            memory_context = " | ".join(st.session_state.user_memory)
            combined_query = f"{memory_context}. Current question: {user_query}"

            placeholder = st.empty()
            with placeholder.container():
                st.info("Retrieving… please wait")

            try:
                t0 = time.time()
                answer = get_answer(combined_query, k=k)
                t1 = time.time()

                add_message("assistant", answer)
                placeholder.empty()
                st.success(f"Done ({t1 - t0:.2f}s)")
            except Exception as e:
                placeholder.empty()
                st.error(f"Error during retrieval/generation: {e}")

    # Render chat history
    for role, text in st.session_state.history:
        if role == "user":
            st.markdown(f"**You:** {text}")
        else:
            st.markdown(f"**Assistant:** {text}")
        st.markdown("---")

    # Footer
    st.markdown(
        "<small>Disclaimer: This tool is for informational purposes only and "
        "is not a substitute for professional medical advice.</small>",
        unsafe_allow_html=True
    )


# -----------------------------
# Entrypoint
# -----------------------------
if __name__ == "__main__":
    if "streamlit" in sys.modules:
        run_streamlit_app()
    else:
        print(
            "\nThis file supports two modes:\n"
            "  - Web UI (Streamlit): streamlit run models/retriever_app.py\n"
            "  - Console: python models/retriever_app.py\n"
        )
        console_chat()
