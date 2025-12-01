import time
from fastapi import FastAPI, HTTPException
from langgraph.graph import StateGraph, END
from models import QuestionRequest, DocumentRequest
from services import EmbeddingService, DocumentStore

app = FastAPI(title="Learning RAG Demo")

# Initialize services
embedding_service = EmbeddingService()
document_store = DocumentStore()

# LangGraph workflow functions
def simple_retrieve(state):
    """Retrieve relevant documents."""
    query = state["question"]
    emb = embedding_service.embed(query)
    state["context"] = document_store.search(query, emb)
    return state

def simple_answer(state):
    """Generate answer from context."""
    ctx = state["context"]
    if ctx:
        state["answer"] = f"I found this: '{ctx[0][:100]}...'"
    else:
        state["answer"] = "Sorry, I don't know."
    return state

# Build workflow
workflow = StateGraph(dict)
workflow.add_node("retrieve", simple_retrieve)
workflow.add_node("answer", simple_answer)
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "answer")
workflow.add_edge("answer", END)
chain = workflow.compile()

# API endpoints
@app.post("/ask")
def ask_question(req: QuestionRequest):
    """Ask a question."""
    start = time.time()
    try:
        result = chain.invoke({"question": req.question})
        return {
            "question": req.question,
            "answer": result["answer"],
            "context_used": result.get("context", []),
            "latency_sec": round(time.time() - start, 3)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/add")
def add_document(req: DocumentRequest):
    """Add a document."""
    try:
        emb = embedding_service.embed(req.text)
        doc_id = document_store.add_document(req.text, emb)
        return {"id": doc_id, "status": "added"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
def status():
    """Get system status."""
    return {
        "qdrant_ready": document_store.using_qdrant,
        "in_memory_docs_count": document_store.get_count(),
        "graph_ready": chain is not None
    }