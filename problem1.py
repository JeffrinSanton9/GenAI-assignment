import os
import json
import re
from typing import List, Dict, Tuple
import math
from rag import RAGSystem

class HRRAGSystem(RAGSystem):
    """RAG System for Employee Knowledge Base"""
    
    def setup(self):
        """Load HR policies"""
        self.load_documents('/home/jeff/Documents/Cocurricular_Studing/GenAIdevelopment/assignment1/data_a_hr_policies.txt', 'hr_policy')
    
    def query_policy(self, question: str) -> Dict:
        """Query HR policies"""
        result = self.rag_query(question)
        result['problem'] = 'A. Employee Knowledge Base'
        return result

t = HRRAGSystem()
while(True):
    query = input("Enter query (exit to quit): ")
    if(query == "exit"):
        break
    print(t.query_policy(query)["response"])

