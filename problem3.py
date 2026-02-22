import os
from typing import List, Dict
from rag import RAGSystem

class SupportTicketRAGSystem(RAGSystem):
    """RAG System for Customer Support"""
    
    def setup(self):
        """Load support tickets"""
        self.load_documents('/home/jeff/Documents/Cocurricular_Studing/GenAIdevelopment/assignment1/data_c_support_tickets.txt', 'support_ticket')
    
    def suggest_resolution(self, ticket_description: str) -> Dict:
        """Suggest resolution based on similar past tickets"""
        # Retrieve similar tickets
        retrieved_docs = self.retrieve(ticket_description, top_k=2)
        
        # Build context
        context = "\n---\n".join([doc for doc, _ in retrieved_docs])
        
        # Generate suggestion
        prompt = f"""You are a helpful support agent. Based on similar past tickets, suggest a professional response.

PAST TICKETS:
{context}

NEW TICKET:
{ticket_description}

SUGGESTED RESPONSE:
"""
        
        response = self.generate_with_ollama(prompt)
        
        result = {
            'query': ticket_description,
            'retrieved_documents': len(retrieved_docs),
            'context': context[:500] + "..." if len(context) > 500 else context,
            'suggested_response': response,
            'problem': 'C. Customer Support Autocomplete'
        }
        return result
t = SupportTicketRAGSystem()
while(True):
    query = input("Enter the prompt (exit to quit): ")
    if(query == "exit"):
        break
    print(t.suggest_resolution(query)["suggested_response"])
