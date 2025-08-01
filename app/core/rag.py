# app/core/rag.py

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import tempfile
import os

# --- Model Imports ---
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.chat_models import ChatOllama

def process_document_to_faiss(uploaded_file, embeddings_model):
    """
    Loads a PDF from an uploaded file, chunks it, and creates an in-memory FAISS vector store.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_file_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        if not splits:
            raise ValueError("Could not extract any text from the PDF. The document might be a scanned image or empty.")
        vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings_model)
    finally:
        os.remove(tmp_file_path)
    return vectorstore

def create_rag_chain(language="Vietnamese"):
    """
    Creates the RAG chain, dynamically selecting the model provider and language.
    Priority: OpenAI > Hugging Face > Ollama (local).
    """
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    if os.getenv("OPENAI_API_KEY"):
        print("Using OpenAI models.")
        embeddings = OpenAIEmbeddings()
        # Use a model that supports JSON mode for reliable output
        llm = ChatOpenAI(model_name="gpt-4o", temperature=0).bind(
            response_format={"type": "json_object"}
        )
    elif os.getenv("HUGGINGFACEHUB_API_TOKEN"):
        print("Using Hugging Face models.")
        repo_id = "google/flan-t5-large"
        llm = HuggingFaceEndpoint(repo_id=repo_id, max_new_tokens=1024, temperature=0.7)
    else:
        print("Using local Ollama model via Docker Compose.")
        ollama_base_url = f"http://{os.getenv('OLLAMA_HOST', 'localhost')}:11434"
        # Bind to JSON format for Ollama
        llm = ChatOllama(base_url=ollama_base_url, model="llama3", temperature=0, format="json")

    # --- DYNAMIC PROMPT SELECTION ---
    if language == "English":
        prompt_template_str = """You are an expert quiz creator. Based ONLY on the provided context, generate a series of multiple-choice questions to help a student learn.
Your response MUST be a single JSON object containing a key "questions" which is a list of question objects.
Each question object must have the following keys: "question_text", "question_type", "options", "correct_answer", and "explanation".
The "question_type" must be "single" for radio buttons (one correct answer).
The "options" key must be a list of strings.
The "correct_answer" key must be a list containing the exact string of the correct option.
The "explanation" must be a brief reason why the answer is correct, based on the context.

Context:
{context}

User Request: {question}

JSON Output:
"""
    else: # Default to Vietnamese
        prompt_template_str = """Bạn là một chuyên gia tạo câu hỏi trắc nghiệm. Chỉ dựa vào ngữ cảnh được cung cấp, hãy tạo một loạt câu hỏi trắc nghiệm để giúp sinh viên học tập.
Phản hồi của bạn BẮT BUỘC phải là một đối tượng JSON duy nhất chứa khóa "questions", là một danh sách các đối tượng câu hỏi.
Mỗi đối tượng câu hỏi phải có các khóa sau: "question_text", "question_type", "options", "correct_answer", và "explanation".
"question_type" phải là "single" cho các nút radio (một câu trả lời đúng).
Khóa "options" phải là một danh sách các chuỗi.
Khóa "correct_answer" phải là một danh sách chứa chuỗi chính xác của phương án đúng.
"explanation" phải là một lý do ngắn gọn tại sao câu trả lời đó đúng, dựa trên ngữ cảnh.

Ngữ cảnh:
{context}

Yêu cầu người dùng: {question}

Dữ liệu JSON:
"""

    prompt = ChatPromptTemplate.from_template(prompt_template_str)
    
    rag_chain = (
        prompt
        | llm
        | JsonOutputParser()
    )
    
    return rag_chain, embeddings
