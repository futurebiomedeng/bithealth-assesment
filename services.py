import random
from typing import List
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

class EmbeddingService:
    """Handles text embedding generation."""
    
    def __init__(self, dimension: int = 128):
        self.dimension = dimension
    
    def embed(self, text: str) -> List[float]:
        """Generate deterministic embedding for text."""
        random.seed(abs(hash(text)) % 10000)
        return [random.random() for _ in range(self.dimension)]


class DocumentStore:
    """Manages document storage with Qdrant or in-memory fallback."""
    
    def __init__(self, qdrant_url: str = "http://localhost:6333"):
        self.docs_memory = []
        self.doc_counter = 0
        
        # Try Qdrant, fallback to in-memory
        try:
            self.qdrant = QdrantClient(qdrant_url)
            self.qdrant.recreate_collection(
                collection_name="demo_collection",
                vectors_config=VectorParams(size=128, distance=Distance.COSINE)
            )
            self.using_qdrant = True
            print("✓ Using Qdrant")
        except Exception as e:
            print(f"Qdrant not available. Falling back to in-memory list.")
            self.qdrant = None
            self.using_qdrant = False
    
    def add_document(self, text: str, embedding: List[float]) -> int:
        """Add document and return its ID."""
        doc_id = self.doc_counter
        self.doc_counter += 1
        
        if self.using_qdrant:
            self.qdrant.upsert(
                collection_name="demo_collection",
                points=[PointStruct(id=doc_id, vector=embedding, payload={"text": text})]
            )
        else:
            self.docs_memory.append(text)
        
        return doc_id
    
    def search(self, query: str, query_embedding: List[float]) -> List[str]:
        """Search for relevant documents."""
        results = []
        
        if self.using_qdrant:
            hits = self.qdrant.search(
                collection_name="demo_collection",
                query_vector=query_embedding,
                limit=2
            )
            results = [hit.payload["text"] for hit in hits]
        else:
            # In-memory keyword search
            for doc in self.docs_memory:
                if query.lower() in doc.lower():
                    results.append(doc)
            if not results and self.docs_memory:
                results = [self.docs_memory[0]]
        
        return results
    
    def get_count(self) -> int:
        """Get document count."""
        return len(self.docs_memory)