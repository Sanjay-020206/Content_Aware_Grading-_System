import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
import spacy

class ContextEvaluator:
    def __init__(self, model_name='sentence-transformers/all-mpnet-base-v2'):
        print(f"Loading Sentence Embedding Model: {model_name}...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SentenceTransformer(model_name, device=self.device)

        # Spacy for basic sentence tokenization (optional if text is already chunked)
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except OSError:
            import os
            os.system('python -m spacy download en_core_web_sm')
            self.nlp = spacy.load('en_core_web_sm')
            
        print("Context Evaluator Loaded.")

    def evaluate_similarity(self, model_answer: str, student_answer: str) -> float:
        """
        Calculates the cosine similarity between the model answer and student answer.
        Returns a score between 0.0 and 1.0.
        """
        if not student_answer.strip():
            return 0.0
            
        # Encode both answers into dense vectors
        # Using a single block of text for overall context matching
        embeddings = self.model.encode([model_answer, student_answer], convert_to_tensor=True)
        
        # Calculate cosine similarity
        cosine_sim = F.cosine_similarity(embeddings[0].unsqueeze(0), embeddings[1].unsqueeze(0)).item()
        
        # Clip to ensure it stays strictly within [0, 1] bounds
        score = max(0.0, min(1.0, cosine_sim))
        
        return round(score, 4)
        
    def generate_score_label(self, similarity_score: float) -> str:
        """
        Converts the raw similarity score into a descriptive label 
        based on the evaluation logic requested.
        """
        if similarity_score >= 0.85:
            return "Full Marks"
        elif 0.70 <= similarity_score < 0.85:
            return "Good Marks"
        elif 0.50 <= similarity_score < 0.70:
            return "Partial Marks"
        else:
            return "Low/No Marks"

if __name__ == "__main__":
    # Test block
    evaluator = ContextEvaluator()
    model_ans = "Deadlock happens when a set of processes are blocked because each is holding a resource and waiting for another resource held by another process in the set."
    student_ans = "A system halts when processes wait on each other in a circular fashion for resources they are currently holding."
    
    score = evaluator.evaluate_similarity(model_ans, student_ans)
    label = evaluator.generate_score_label(score)
    print(f"\nModel Answer:   {model_ans}")
    print(f"Student Answer: {student_ans}")
    print(f"\nSimilarity Score: {score}")
    print(f"Grade Label:      {label}")
