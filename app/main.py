# app/main.py

import streamlit as st
from core.rag import process_document_to_faiss, create_rag_chain
import os
from dotenv import load_dotenv
from langchain_core.runnables import RunnablePassthrough
import json

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="DocuMentor - AI Study Assistant",
    page_icon="🎓",
    layout="wide"
)

# --- APPLICATION STATE ---
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'document_processed' not in st.session_state:
    st.session_state.document_processed = False
if 'processed_file_name' not in st.session_state:
    st.session_state.processed_file_name = ""
if 'language' not in st.session_state:
    st.session_state.language = "Vietnamese"
if 'quiz_data' not in st.session_state:
    st.session_state.quiz_data = None
if 'user_answers' not in st.session_state:
    st.session_state.user_answers = {}
if 'quiz_validated' not in st.session_state:
    st.session_state.quiz_validated = False

# --- LOAD ENVIRONMENT VARIABLES & INITIALIZE MODELS ---
load_dotenv()

def get_model_provider():
    if os.getenv("OPENAI_API_KEY"): return "OpenAI"
    if os.getenv("HUGGINGFACEHUB_API_TOKEN"): return "Hugging Face"
    return "Ollama (Local)"

model_provider = get_model_provider()

# --- SIDEBAR ---
with st.sidebar:
    st.header("Your Document")
    if st.session_state.document_processed:
        st.success(f"Indexed: {st.session_state.processed_file_name}")
        if st.button("Clear Document & Quiz"):
            st.session_state.vector_store = None
            st.session_state.document_processed = False
            st.session_state.processed_file_name = ""
            st.session_state.quiz_data = None
            st.session_state.user_answers = {}
            st.session_state.quiz_validated = False
            st.rerun()
    else:
        uploaded_file = st.file_uploader("Upload a new PDF", type="pdf")
        if st.button("Process Document"):
            if uploaded_file:
                with st.spinner("Processing document..."):
                    try:
                        _, embeddings_model = create_rag_chain(st.session_state.language)
                        st.session_state.vector_store = process_document_to_faiss(uploaded_file, embeddings_model)
                        st.session_state.document_processed = True
                        st.session_state.processed_file_name = uploaded_file.name
                        st.rerun()
                    except ValueError as e: st.error(f"Error: {e}")
            else: st.warning("Please upload a PDF file first.")
    
    st.divider()
    st.header("Settings")
    st.session_state.language = st.selectbox("Answer Language", ("Vietnamese", "English"))

# --- MAIN UI ---
st.title("🎓 DocuMentor - Your Personal Study Assistant")
st.markdown(f"**Model Provider:** `{model_provider}`")

if st.session_state.document_processed:
    # Use columns for the prompt input and the new quiz button
    col1, col2 = st.columns([3, 1])
    
    with col1:
        prompt = st.text_input(
            "What kind of quiz would you like? (e.g., 'create 5 multiple-choice questions')",
            key="quiz_prompt",
            # Disable the input if a quiz is already generated
            disabled=(st.session_state.quiz_data is not None)
        )

    with col2:
        # This button will only be useful if there's a quiz to clear
        if st.session_state.quiz_data is not None:
            # Add some vertical space to align the button better
            st.write("") 
            st.write("")
            if st.button("Create New Quiz"):
                st.session_state.quiz_data = None
                st.session_state.user_answers = {}
                st.session_state.quiz_validated = False
                # The problematic line that caused the error has been removed.
                st.rerun()

    if prompt and not st.session_state.quiz_data:
        with st.spinner("Generating quiz..."):
            try:
                rag_chain, _ = create_rag_chain(st.session_state.language)
                retriever = st.session_state.vector_store.as_retriever()
                context_chain = retriever | (lambda docs: "\n\n".join(doc.page_content for doc in docs))
                full_chain = {"context": context_chain, "question": RunnablePassthrough()} | rag_chain
                response = full_chain.invoke(prompt)
                st.session_state.quiz_data = response
                st.session_state.user_answers = {}
                st.session_state.quiz_validated = False
                st.rerun() # Rerun to disable the prompt and show the button
            except (json.JSONDecodeError, KeyError, IndexError) as e:
                st.error(f"Could not generate a valid quiz. The model may not support the requested format. Error: {e}")
                st.session_state.quiz_data = None

    if st.session_state.quiz_data:
        st.header("Quiz Time!")
        quiz_form = st.form("quiz_form")
        with quiz_form:
            for i, q in enumerate(st.session_state.quiz_data.get("questions", [])):
                st.subheader(f"Question {i+1}: {q['question_text']}")
                if q.get('question_type') == 'single':
                    options = q.get('options', [])
                    if options:
                        st.session_state.user_answers[i] = st.radio("Select one answer:", options, key=f"q_{i}")
                st.divider()
            
            submitted = st.form_submit_button("Validate Answers")
            if submitted:
                st.session_state.quiz_validated = True
        
        if st.session_state.quiz_validated:
            st.header("Results")
            correct_count = 0
            total_questions = len(st.session_state.quiz_data.get("questions", []))
            for i, q in enumerate(st.session_state.quiz_data.get("questions", [])):
                user_ans = st.session_state.user_answers.get(i)
                # Handle case where correct_answer might be missing or empty
                correct_ans_list = q.get('correct_answer', [])
                correct_ans = correct_ans_list[0] if correct_ans_list else None
                
                st.subheader(f"Question {i+1}: {q['question_text']}")
                if user_ans == correct_ans:
                    st.success(f"Your answer: {user_ans} (Correct!)")
                    correct_count += 1
                else:
                    st.error(f"Your answer: {user_ans} (Incorrect)")
                    if correct_ans:
                        st.info(f"Correct answer: {correct_ans}")
                
                if 'explanation' in q:
                    with st.expander("See explanation"):
                        st.markdown(q['explanation'])
                st.divider()
            
            if total_questions > 0:
                st.balloons()
                st.success(f"You got {correct_count} out of {total_questions} correct!")

else:
    st.info("Please upload and process a document to begin.")
