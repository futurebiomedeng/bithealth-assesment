# RAG Service
A more maintainable implementation of the RAG (Retrieval-Augmented Generation) demo service.

## What Changed
The refactored version reorganizes the original single-file implementation into a cleaner structure while preserving all functionality.

### Key Responsibilities Identified
Handling HTTP requests → FastAPI endpoints in main.py
Managing document storage → DocumentStore class in services.py
Generating embeddings → EmbeddingService class in services.py
Executing retrieval workflow → LangGraph functions in main.py

### Classes Created
EmbeddingService: Encapsulates the fake embedding generation logic
DocumentStore: Manages Qdrant client, in-memory fallback, and all document operations


## Setup and Installation
### Install dependencies
pip install fastapi uvicorn langgraph qdrant-client pydantic

### Running the Application
Run with Qdrant (if you have it running locally on port 6333)
uvicorn main:app --reload

Or run without Qdrant (automatically uses in-memory fallback)
uvicorn main:app --reload