"""
Transformer-based Arabic QA System
Retrieval: BM25Okapi (Q+A combined) | Extraction: AraELECTRA (Arabic SQuAD)
"""

from rank_bm25 import BM25Okapi
from lightweight_qa_system import ArabicTextPreprocessor

FALLBACK_QUESTIONS = [
    "What is a CPU?",
    "What is a mechanical keyboard?",
    "What is Artificial Intelligence?",
    "How to install packages on Arch Linux?",
    "What is Python used for?",
    "How does Python define code blocks?",
    "What does the sudo command do?",
    "What is RAM?",
    "What is Deep Learning?",
    "What is Git?",
]

FALLBACK_ANSWERS = [
    "The CPU (Central Processing Unit) is the primary component of a computer that acts as its 'brain.' It performs calculations and executes instructions.",
    "A mechanical keyboard uses physical switches under the keys to transmit typing signals, providing better tactile feedback and durability than membrane keyboards.",
    "Artificial Intelligence (AI) refers to the simulation of human intelligence in machines. Natural Language Processing (NLP) is a specific subfield of AI focused on text.",
    "To install packages on Arch Linux, the default package manager is Pacman. You can sync and update the system using the command 'sudo pacman -Syu'.",
    "The Python programming language is widely used in data science, machine learning, and web development due to its simplicity and vast ecosystem of libraries.",
    "Python uses indentation to define code blocks instead of curly braces. This makes Python code more readable and forces consistent formatting.",
    "The sudo command on Linux allows authorized users to run commands with superuser privileges. Use it carefully to avoid system damage.",
    "RAM (Random Access Memory) is temporary storage that your computer uses to store data for currently running programs. It is much faster than storage drives.",
    "Deep Learning is a subset of machine learning that uses neural networks with many layers. It excels at tasks like image recognition and natural language processing.",
    "Git is a distributed version control system that tracks changes in source code. GitHub is a popular platform for hosting Git repositories.",
]

ARABIC_QA_MODEL = "ZeyadAhmed/AraElectra-Arabic-SQuADv2-QA"


class TransformerQASystem:
    def __init__(self, data=None):
        if data is not None:
            self.questions = data['question'].tolist()
            self.answers = data['answer'].tolist()
            self.preprocessor = ArabicTextPreprocessor()
            # Index Q+A combined for better retrieval
            combined = [
                self.preprocessor.normalize_text(q) + ' ' + self.preprocessor.normalize_text(a)
                for q, a in zip(self.questions, self.answers)
            ]
            tokenized = [self.preprocessor.tokenize(c) for c in combined]
        else:
            self.questions = FALLBACK_QUESTIONS
            self.answers = FALLBACK_ANSWERS
            self.preprocessor = None
            tokenized = [q.lower().split() for q in self.questions]

        self.bm25 = BM25Okapi(tokenized)
        self._pipeline = None

    def _get_pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline
            self._pipeline = pipeline(
                "question-answering",
                model=ARABIC_QA_MODEL,
                tokenizer=ARABIC_QA_MODEL,
                device="cpu",
            )
        return self._pipeline

    def answer(self, query, top_k=6, threshold=0.3):
        """
        Retrieve top-K contexts via BM25Okapi, run Arabic QA on each,
        return the best result or a fallback full answer.
        """
        if self.preprocessor:
            tokenized_q = self.preprocessor.tokenize(query)
        else:
            tokenized_q = query.lower().split()

        scores = self.bm25.get_scores(tokenized_q)
        n_candidates = min(top_k, len(scores))
        best_indices = scores.argsort()[-n_candidates:][::-1]

        pipe = self._get_pipeline()
        best = None

        for idx in best_indices:
            context = self.answers[idx]
            if len(context) > 2048:
                context = context[:2048]
            try:
                result = pipe(question=query, context=context)
                confidence = float(result['score'])
                if best is None or confidence > best['confidence']:
                    best = {
                        'answer': result['answer'],
                        'confidence': confidence,
                        'context': self.answers[idx],
                        'matched_question': self.questions[idx],
                        'context_index': int(idx),
                        'question': query,
                    }
            except Exception:
                continue

        if best and best['confidence'] >= threshold:
            return best

        # Fallback: return the full answer from the top BM25 result
        fallback_idx = int(best_indices[0]) if len(best_indices) > 0 else 0
        return {
            'answer': self.answers[fallback_idx][:512],
            'confidence': 0.0,
            'context': self.answers[fallback_idx],
            'matched_question': self.questions[fallback_idx],
            'context_index': fallback_idx,
            'question': query,
        }

    def get_documents(self):
        return self.questions
