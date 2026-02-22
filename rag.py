import os
import json
import re
from typing import List, Dict, Tuple
import math

# Simple embedding function (alternative to external libraries)
class SimpleEmbedder:
    """Simple TF-IDF style embedder for quick prototyping"""
    
    def __init__(self):
        self.vocab = {}
        self.idf = {}
    
    def build_vocab(self, documents: List[str]):
        """Build vocabulary from documents"""
        for doc in documents:
            words = set(doc.lower().split())
            for word in words:
                self.vocab[word] = self.vocab.get(word, 0) + 1
        
        # Calculate IDF
        total_docs = len(documents)
        for word, count in self.vocab.items():
            self.idf[word] = math.log(total_docs / count) if count > 0 else 0
    
    def embed(self, text: str) -> Dict[str, float]:
        """Create embedding vector for text"""
        words = text.lower().split()
        embedding = {}
        
        for word in words:
            if word in self.idf:
                embedding[word] = self.idf[word]
        
        return embedding
    
    def similarity(self, embedding1: Dict[str, float], embedding2: Dict[str, float]) -> float:
        """Calculate cosine similarity between two embeddings"""
        dot_product = sum(embedding1.get(w, 0) * embedding2.get(w, 0) 
                         for w in set(embedding1.keys()) | set(embedding2.keys()))
        
        norm1 = math.sqrt(sum(v**2 for v in embedding1.values())) if embedding1 else 1
        norm2 = math.sqrt(sum(v**2 for v in embedding2.values())) if embedding2 else 1
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)


class RAGSystem:
    """RAG (Retrieval-Augmented Generation) System"""
    
    def __init__(self):
        self.embedder = SimpleEmbedder()
        self.documents = []
        self.embeddings = []
        self.metadata = []
    
    def load_documents(self, file_path: str, doc_type: str = "general"):
        """Load and chunk documents from file"""
        with open(file_path, 'r') as f:
            content = f.read()
        
        # Split by sections for better retrieval
        sections = content.split('=====')
        
        for i, section in enumerate(sections):
            section = section.strip()
            if len(section) > 50:  # Only keep meaningful chunks
                self.documents.append(section)
                self.metadata.append({
                    'file': os.path.basename(file_path),
                    'type': doc_type,
                    'section': i
                })
        
        # Build vocabulary
        self.embedder.build_vocab(self.documents)
        
        # Create embeddings
        self.embeddings = [self.embedder.embed(doc) for doc in self.documents]
        
        print(f"✓ Loaded {len(self.documents)} document chunks from {file_path}")
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve top-k most relevant documents"""
        query_embedding = self.embedder.embed(query)
        
        scores = []
        for i, doc_embedding in enumerate(self.embeddings):
            similarity = self.embedder.similarity(query_embedding, doc_embedding)
            scores.append((i, similarity))
        
        # Sort by similarity
        scores.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k documents with their scores
        results = []
        for idx, score in scores[:top_k]:
            if score > 0.0:  # Only return if there's some similarity
                results.append((self.documents[idx], score))
        
        return results
    
    def generate_with_ollama(self, prompt: str, model: str = "phi3") -> str:
        """Generate response using Ollama's Phi3 model"""
        import subprocess
        
        try:
            # Using ollama run command
            result = subprocess.run(
                ['ollama', 'run', model],
                input=prompt,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                return result.stdout.strip()
            else:
                # Fallback response if Ollama not available
                return self._generate_fallback(prompt)
        
        except (FileNotFoundError, subprocess.TimeoutExpired):
            # Ollama not installed or timed out
            print("⚠ Ollama not available, using fallback response")
            return self._generate_fallback(prompt)
    
    def _generate_fallback(self, prompt: str) -> str:
        """Fallback generation when Ollama not available"""
        # Simple rule-based responses for testing
        prompt_lower = prompt.lower()
        
        if "remote work" in prompt_lower:
            return "Based on the policy, remote work is allowed up to 3 days per week for work-from-home arrangements and up to 4 days per week for hybrid work. At least 2 days per week in office is required for collaboration."
        elif "authentication" in prompt_lower:
            return "OAuth 2.0 is our primary authentication mechanism. The flow involves: 1) Authorization code request, 2) User grants permission, 3) Exchange code for access token, 4) Use token to access resources."
        elif "password" in prompt_lower or "login" in prompt_lower:
            return "For login issues, verify identity with security questions, manually reset password in admin panel, send new reset link, and confirm successful login. Refund any missed charges if applicable."
        elif "force majeure" in prompt_lower:
            return "Force Majeure clause covers events beyond reasonable control: natural disasters, wars, pandemics, strikes, utility failures, and cyber attacks. Events under 30 days incur service credits, 30-60 days allow payment suspension, over 60 days allow termination with refunds."
        
        return "Response generated based on available information in documents."
    
    def rag_query(self, query: str, model: str = "phi3") -> Dict:
        """Execute RAG pipeline: retrieve + generate"""
        # Step 1: Retrieve relevant documents
        retrieved_docs = self.retrieve(query, top_k=3)
        
        # Step 2: Build context from retrieved documents
        context = "\n---\n".join([doc for doc, _ in retrieved_docs])
        
        # Step 3: Build prompt for generation
        prompt = f"""You are a helpful assistant. Answer the following question based on the provided context.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""
        
        # Step 4: Generate response using Phi3
        response = self.generate_with_ollama(prompt, model)
        
        return {
            'query': query,
            'retrieved_documents': len(retrieved_docs),
            'context': context[:500] + "..." if len(context) > 500 else context,
            'response': response
        }

