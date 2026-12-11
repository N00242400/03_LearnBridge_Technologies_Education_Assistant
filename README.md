LearnBridge Technologies — Education Policy Assistant

LearnBridge is an evidence based AI education policy assistant built using several technologies:

LangChain: A framework that connects the AI model to tools and documents, allowing it to retrieve information and answer student questions.

FAISS: A vector database that stores document embeddings and helps the application find relevant information from the PDF documents.

Docling: A document processing tool that extracts text and information from PDF files so the application can use them.

Pydantic: A data validation library that checks that AI responses follow the required structure and contain the expected fields.

Gradio: A Python framework used to create the frontend, allowing students to interact with the assistant through a web interface.

1. Installation

Clone the repository and navigate into the application directory.

git clone https://github.com/N00242400/03_LearnBridge_Technologies_Education_Assistant.git

cd YOUR_PROJECT_FOLDER/app

Create a Python virtual environment:

python3 -m venv .venv

Activate it on macOS/Linux:

source .venv/bin/activate

On Windows:

.venv\Scripts\activate

Install the project dependencies:

pip install -r requirements.txt

2. Environment Configuration

Create your local environment file:

# Create the virtual environment (only needed once)
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate

3. Document Ingestion and Vector Store

The application uses Docling to extract content from PDF documents, RecursiveCharacterTextSplitter to split the extracted content, HuggingFace sentence-transformer embeddings and FAISS for vector storage.

To build or update the vector store, run:

python -c "from ingest import get_vectorstore; get_vectorstore()"

The application processes the PDF documents in documents/ and stores the resulting vector index in .faiss_cache/.

The ingestion process maintains a document manifest to identify added, modified or deleted PDFs. Unchanged documents can reuse their existing indexed chunks.

The first run downloads the embedding model and creates the index. Subsequent runs can reuse the saved index.

4. Launching the Application

With the virtual environment activated and .env configured, launch the Gradio application:

python app.py

Open the local address displayed in the terminal:

http://127.0.0.1:7860

5. Running the Automated Evaluation Suite

The project includes an automated evaluation script that tests the assistant against a collection of predefined questions.
Run the evaluation suite from the application directory:

python answer_evaluation.py

On macOS, if required by the local numerical libraries, use:

KMP_DUPLICATE_LIB_OK=TRUE python answer_evaluation.py

The evaluation compares baseline and improved retrieval configurations and records results including:

Expected answer status.

Required fact coverage.

Abstention accuracy.

Citation document-ID linkage.

Evaluation errors.

The generated evaluation results are saved in the evaluation_results/ directory.