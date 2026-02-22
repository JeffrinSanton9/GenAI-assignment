import os
from typing import List, Dict
from rag import RAGSystem
class LegalRAGSystem(RAGSystem):
    """RAG System for Legal and Compliance Documents"""
    
    def setup(self):
        """Load legal documents"""
        self.load_documents('/home/jeff/Documents/Cocurricular_Studing/GenAIdevelopment/assignment1/data_d_legal_contracts.txt', 'legal_contract')
    
    def query_contract(self, question: str) -> Dict:
        """Query contract for specific clauses"""
        result = self.rag_query(question)
        result['problem'] = 'D. Legal Compliance Audit'
        return result

t = LegalRAGSystem()
while(True):
    query = input("Enter the query (exit to quit): ")
    if(query == "exit"):
        break
    print(t.query_contract(query)["response"])

