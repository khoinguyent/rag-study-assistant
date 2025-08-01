🎓 DocuMentor - RAG Study Assistant (Vietnamese Edition)
DocuMentor is a web application that helps students study by generating answers and questions from their PDF documents (e.g., lecture notes, textbooks, research papers). This version is specifically configured to handle documents and user interactions in Vietnamese.

This project uses a Retrieval-Augmented Generation (RAG) architecture with LangChain, FAISS for in-memory vector storage, and Streamlit for the user interface.

Features (Free Tier)
Upload PDF: Users can upload any PDF document.

Vietnamese Language Support: Optimized for processing and interacting with Vietnamese text.

In-Memory Processing: The document is processed and indexed in memory for the duration of the session using FAISS.

Q&A: Ask questions about the document's content.

Question Generation: Ask the assistant to create study questions for you.

Privacy-focused: Documents are discarded when the user session ends.

Dockerized: Ready for easy deployment.

How to Run and Test the Project
You can run this project in two ways: locally on your machine or using Docker.

Prerequisites
Python 3.9+ (for local setup)

Docker Desktop (for Docker setup)

An OpenAI API Key. You can get one from the OpenAI Platform.

Method 1: Running Locally
This method is best for development and making changes to the code.

Step 1: Set up the project
Ensure you have all the project files in a single directory as previously described.

Step 2: Create a virtual environment
Open your terminal in the project's root directory and run:

# For macOS/Linux
python3 -m venv venv
source venv/bin/activate

# For Windows
python -m venv venv
venv\Scripts\activate

Step 3: Install dependencies
Install all the required Python packages from the requirements.txt file.

pip install -r requirements.txt

Step 4: Set up your environment variable
Create a file named .env in the project's root directory. Add your OpenAI API key to this file:

OPENAI_API_KEY="sk-..."

Step 5: Run the application
Execute the following command in your terminal:

streamlit run app/main.py

Your web browser should automatically open to http://localhost:8501.

Method 2: Running with Docker
This method is best for a stable deployment or for running the application without installing Python or dependencies on your machine.

Step 1: Build the Docker image
Make sure Docker Desktop is running. Then, open your terminal in the project's root directory and run:

docker build -t rag-study-app .

This command builds a Docker image named rag-study-app based on the Dockerfile.

Step 2: Run the Docker container
Run the image as a container. You must pass your OpenAI API key to the container as an environment variable (-e).

docker run -p 8501:8501 -e OPENAI_API_KEY="sk-..." --name rag-app-container rag-study-app

The application is now running inside the container. You can access it in your web browser at http://localhost:8501.

How to Test the Application
Once the application is running (using either method), follow these steps to test it:

Open the Web Interface: Navigate to http://localhost:8501 in your browser.

Upload a Document: In the sidebar on the left, click "Browse files" and select a PDF document (preferably in Vietnamese to test the language capabilities).

Process the Document: Click the "Process Document" button. You will see a spinner while the document is being loaded, chunked, and indexed by FAISS. A success message will appear when it's done.

Ask a Question: In the main area, type a question in the text box. For example:

Tóm tắt nội dung chính của tài liệu này. (Summarize the main content of this document.)

Tạo 3 câu hỏi trắc nghiệm về chương 1. (Create 3 multiple-choice questions about Chapter 1.)

Verify the Answer: The application will show a "Thinking..." spinner and then display the AI-generated answer. Check if the answer is relevant to the document's content and is in Vietnamese.