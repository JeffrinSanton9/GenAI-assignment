import os
import json
import re
from typing import List, Dict, Tuple
import math
from rag import RAGSystem
class TechDocRAGSystem(RAGSystem):
    """RAG System for Technical Documentation"""
    
    def setup(self):
        """Load API documentation"""
        self.load_documents('/home/jeff/Documents/Cocurricular_Studing/GenAIdevelopment/assignment1/data_b_api_docs.txt', 'api_docs')
    
    def query_documentation(self, question: str) -> Dict:
        """Query technical documentation"""
        result = self.rag_query(question)
        result['problem'] = 'B. Technical Documentation Support'
        return result

t = TechDocRAGSystem()
while(True):
    query = input("Enter query (exit to quit): ")
    if(query == "exit"):
        break
    print(t.query_documentation(query)["response"])

