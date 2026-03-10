import spacy
from typing import Set, Tuple, List

class KeywordEvaluator:
    def __init__(self):
        """
        Initializes the Keyword Evaluator using the lightweight SpaCy English model.
        """
        print("Loading NLP Keyword Model...")
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            import os
            print("Downloading en_core_web_sm...")
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
        print("NLP Keyword Model loaded successfully.")

    def extract_keywords(self, text: str) -> Set[str]:
        """
        Extracts important technical keywords from a block of text.
        Focuses on Nouns, Proper Nouns, and core Adjectives, lemmatizing them
        so words like 'processes' and 'process' match equally.
        """
        doc = self.nlp(text.lower())
        keywords = set()
        for token in doc:
            # We ignore standard stop words and punctuation
            if not token.is_stop and not token.is_punct and not token.is_space:
                # We want core subject matter words
                if token.pos_ in ['NOUN', 'PROPN', 'ADJ', 'VERB']:
                    keywords.add(token.lemma_)
        return keywords

    def evaluate_keywords(self, expected_answer: str, student_answer: str) -> Tuple[int, int, float, List[str]]:
        """
        Compares the student's text against the faculty's text to find missing terminology.
        Returns:
            found_count (int): How many expected keywords were used.
            total_expected (int): Total important words to hit.
            coverage (float): Percentage (0.0 to 1.0) of keywords hit.
            missing_keywords (List[str]): List of the exact lemmas missed.
        """
        expected_kws = self.extract_keywords(expected_answer)
        student_kws = self.extract_keywords(student_answer)
        
        if not expected_kws:
            return 0, 0, 1.0, []
            
        found_kws = expected_kws.intersection(student_kws)
        missing_kws = expected_kws - student_kws
        
        coverage = len(found_kws) / len(expected_kws)
        
        return len(found_kws), len(expected_kws), coverage, list(missing_kws)

if __name__ == "__main__":
    # Internal Test
    evaluator = KeywordEvaluator()
    model_ans = "A deadlock occurs when processes hold resources in a circular wait condition."
    student_ans = "The system freezes holding resources waiting."
    
    f, t, cov, missing = evaluator.evaluate_keywords(model_ans, student_ans)
    print(f"Coverage: {cov*100:.2f}% ({f}/{t})")
    print(f"Missing: {missing}")
