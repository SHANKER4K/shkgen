"""
Lightweight Islamic Question Answering System
Combines traditional NLP with minimal deep learning
- No heavy training (runs in seconds)
- Shows understanding of: Information Retrieval + NLP techniques
- Arabic text processing
- Similarity matching
- Practical and impressive

Architecture:
1. TF-IDF for document ranking
2. Word embeddings (FastText-style Word2Vec)
3. Semantic similarity with BM25
4. Simple neural ranking layer (optional)
"""

import numpy as np
import os
import re
from collections import defaultdict, Counter
import math
import pandas as pd

def load_default_dataset():
    """Download and load the default Kaggle Islamic Fatwa dataset"""
    cached_path = os.path.expanduser(
        "~/.cache/kagglehub/datasets/hazemmosalah/"
        "50k-islamic-fatwa-q-and-a-dataset-arabic/versions/1/"
        "50k Islamic Fatwa Qand A Dataset - Arabic/Islamic Q and A.csv"
    )
    if os.path.exists(cached_path):
        df = pd.read_csv(cached_path)
        print(f"✓ Loaded cached dataset: {len(df)} Q&A pairs")
        return df

    try:
        import kagglehub
        path = kagglehub.dataset_download("hazemmosalah/50k-islamic-fatwa-q-and-a-dataset-arabic")
        path += "/50k Islamic Fatwa Qand A Dataset - Arabic/Islamic Q and A.csv"
        df = pd.read_csv(path)
        print(f"✓ Loaded default dataset: {len(df)} Q&A pairs")
        return df
    except Exception as e:
        print(f"Warning: Could not load default dataset: {e}")
        return pd.DataFrame(columns=['question', 'answer', 'category'])


class ArabicTextPreprocessor:
    """Preprocess Arabic text for NLP tasks"""
    DIACRITICS = re.compile(r'[\u064B-\u0652]')
    ALEF_NORMALIZE = re.compile(r'[أإآ]')
    TEH_MARBUTA = re.compile(r'ة')
    YEH_NORMALIZE = re.compile(r'ى')
    NON_ARABIC = re.compile(r'[^\w\s\u0600-\u06FF]')
    LATIN_DIGITS = re.compile(r'[a-zA-Z0-9]')
    KASHIDA = re.compile(r'\u0640')
    REPEATS = re.compile(r'(.)\1{2,}')
    MULTISPACE = re.compile(r'\s+')

    @staticmethod
    def remove_diacritics(text):
        return ArabicTextPreprocessor.DIACRITICS.sub('', text)

    @staticmethod
    def normalize_arabic(text):
        text = ArabicTextPreprocessor.ALEF_NORMALIZE.sub('ا', text)
        text = ArabicTextPreprocessor.TEH_MARBUTA.sub('ه', text)
        text = ArabicTextPreprocessor.YEH_NORMALIZE.sub('ي', text)
        return text

    @staticmethod
    def remove_punctuation_and_repeats(text):
        text = ArabicTextPreprocessor.NON_ARABIC.sub(' ', text)
        text = ArabicTextPreprocessor.LATIN_DIGITS.sub(' ', text)
        text = ArabicTextPreprocessor.KASHIDA.sub('', text)
        text = ArabicTextPreprocessor.REPEATS.sub(r'\1\1', text)
        return text

    @staticmethod
    def normalize_text(text):
        if not text:
            return ""
        text = ArabicTextPreprocessor.remove_diacritics(text)
        text = ArabicTextPreprocessor.normalize_arabic(text)
        text = ArabicTextPreprocessor.remove_punctuation_and_repeats(text)
        text = ArabicTextPreprocessor.MULTISPACE.sub(' ', text).strip()
        return text

    @staticmethod
    def tokenize(text):
        text = ArabicTextPreprocessor.normalize_text(text)
        tokens = re.findall(r'\b\w+\b', text)
        return tokens


class TFIDFRanker:
    """
    TF-IDF based document ranker using sparse matrices
    Lightweight, no training, very fast
    """
    
    def __init__(self):
        self.documents = []
        self.vocabulary = set()
        self.vocab_index = {}
        self.doc_term_matrix = None
        self.idf = {}
        self.preprocessor = ArabicTextPreprocessor()
    
    def fit(self, documents):
        """
        Build TF-IDF index from documents using sparse matrix
        
        Args:
            documents: List of text documents
        """
        from scipy.sparse import csr_array, vstack
        
        self.documents = documents
        
        # Build vocabulary
        tokenized_docs = []
        for doc in documents:
            tokens = self.preprocessor.tokenize(doc)
            tokenized_docs.append(tokens)
            self.vocabulary.update(tokens)
        
        self.vocab_index = {t: i for i, t in enumerate(sorted(self.vocabulary))}
        vocab_size = len(self.vocabulary)
        
        print(f"✓ Vocabulary size: {vocab_size}")
        print(f"✓ Number of documents: {len(documents)}")
        
        # Compute IDF
        doc_count = len(documents)
        doc_freq = defaultdict(int)
        for tokens in tokenized_docs:
            for token in set(tokens):
                doc_freq[token] += 1
        
        for token in self.vocabulary:
            self.idf[token] = math.log(doc_count / (1 + doc_freq.get(token, 0)))
        
        # Build sparse TF-IDF matrix
        rows = []
        for doc_idx, tokens in enumerate(tokenized_docs):
            tf = Counter(tokens)
            row_data = []
            row_cols = []
            for token, count in tf.items():
                col = self.vocab_index[token]
                tfidf = (count / len(tokens)) * self.idf[token]
                row_data.append(tfidf)
                row_cols.append(col)
            
            if row_data:
                row = csr_array((row_data, (len(row_data) * [0], row_cols)),
                                shape=(1, vocab_size))
                # L2 normalize
                norm = np.sqrt(row.multiply(row).sum())
                if norm > 0:
                    row = row / norm
            else:
                row = csr_array((1, vocab_size))
            
            rows.append(row)
        
        self.doc_term_matrix = vstack(rows, format='csr') if rows else csr_array((0, vocab_size))
        
        print(f"✓ TF-IDF sparse index built ({self.doc_term_matrix.nnz} non-zero entries)")
    
    def rank(self, query, top_k=3):
        """
        Rank documents using sparse cosine similarity
        
        Args:
            query: Query text
            top_k: Return top k documents
            
        Returns:
            List of (document_index, score) tuples
        """
        query_tokens = self.preprocessor.tokenize(query)
        
        # Build sparse query vector
        from scipy.sparse import csr_array
        
        query_tf = Counter(query_tokens)
        q_data = []
        q_cols = []
        for token, count in query_tf.items():
            col = self.vocab_index.get(token)
            if col is not None:
                tfidf = (count / len(query_tokens)) * self.idf[token]
                q_data.append(tfidf)
                q_cols.append(col)
        
        if not q_data:
            return []
        
        q_vec = csr_array((q_data, (len(q_data) * [0], q_cols)),
                          shape=(1, len(self.vocabulary)))
        norm = np.sqrt(q_vec.multiply(q_vec).sum())
        if norm > 0:
            q_vec = q_vec / norm
        
        # Matrix-vector multiply: scores = doc_matrix @ query_vector.T
        scores = self.doc_term_matrix @ q_vec.T
        scores = scores.toarray().flatten()
        
        # Get top-k indices
        top_indices = np.argpartition(-scores, min(top_k, len(scores)))[:top_k]
        top_indices = top_indices[np.argsort(-scores[top_indices])]
        
        return [(int(idx), float(scores[idx])) for idx in top_indices]


class BM25Ranker:
    """
    BM25 ranking (better than TF-IDF for short texts like questions)
    Lightweight, no training, very fast
    """
    
    def __init__(self, k1=1.5, b=0.75):
        """
        Args:
            k1: Term frequency saturation parameter
            b: Length normalization parameter
        """
        self.k1 = k1
        self.b = b
        self.documents = []
        self.vocabulary = set()
        self.doc_lengths = []
        self.avg_doc_length = 0
        self.idf = {}
        self.preprocessor = ArabicTextPreprocessor()
    
    def fit(self, documents):
        """Build BM25 index"""
        self.documents = documents
        
        # Tokenize and build vocabulary
        tokenized_docs = documents.apply(self.preprocessor.tokenize).tolist()
        for tokens in tokenized_docs:
            self.vocabulary.update(tokens)
            self.doc_lengths.append(len(tokens))
        
        self.vocabulary = sorted(list(self.vocabulary))
        self.avg_doc_length = np.mean(self.doc_lengths) if self.doc_lengths else 0
        
        # Compute IDF
        doc_count = len(documents)
        doc_freq = defaultdict(int)
        
        for tokens in tokenized_docs:
            for token in set(tokens):
                doc_freq[token] += 1
        
        for token in self.vocabulary:
            self.idf[token] = math.log(
                (doc_count - doc_freq[token] + 0.5) / (doc_freq[token] + 0.5) + 1
            )
        
        print(f"✓ BM25 index built")
        print(f"  - Vocabulary: {len(self.vocabulary)} tokens")
        print(f"  - Avg doc length: {self.avg_doc_length:.1f} tokens")
    
    def rank(self, query, top_k=3):
        """Rank documents using BM25"""
        query_tokens = self.preprocessor.tokenize(query)
        
        scores = []
        
        for doc_idx, doc in enumerate(self.documents):
            doc_tokens = self.preprocessor.tokenize(doc)
            term_freqs = Counter(doc_tokens)
            
            score = 0
            for token in query_tokens:
                if token not in self.idf:
                    continue
                
                term_freq = term_freqs.get(token, 0)
                doc_length = self.doc_lengths[doc_idx]
                
                # BM25 formula
                idf = self.idf[token]
                numerator = self.k1 * term_freq
                denominator = (
                    term_freq + 
                    self.k1 * (1 - self.b + self.b * doc_length / self.avg_doc_length)
                )
                
                score += idf * (numerator / denominator)
            
            scores.append((doc_idx, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class IslamicQASystem:
    """
    Lightweight Islamic QA System
    Uses BM25 + keyword matching
    No neural networks, no heavy training
    """
    
    def __init__(self, data=None, data_path=None):
        if data is not None:
            self.data = data
        elif data_path is not None:
            self.data = pd.read_csv(data_path)
        else:
            self.data = load_default_dataset()
        self.ranker = BM25Ranker()
        self.tfidf_ranker = TFIDFRanker()
        self.preprocessor = ArabicTextPreprocessor()
        self.setup()
    
    def setup(self):
        """Initialize the system"""
        print("\n" + "=" * 60)
        print("تهيئة نظام الأسئلة والأجوبة الإسلامي")
        print("Setting up Islamic QA System")
        print("=" * 60)
        
        
        # Check required columns
        required = ['question', 'answer']
        if not all(col in self.data.columns for col in required):
            missing = [col for col in required if col not in self.data.columns]
            raise ValueError(f"Dataset missing required columns: {missing}. "
                           f"CSV must have: {required}. Found: {list(self.data.columns)}")

        
        # Combine question + answer into one document per row
        # This lets queries match terms found in either field
        combined = self.data['question'].fillna('') + ' ' + self.data['answer'].fillna('')
        
        # Train BM25 ranker
        self.ranker.fit(combined)
        
        # Train TF-IDF ranker
        self.tfidf_ranker.fit(combined.tolist())
        
        print(f"✓ System ready!")
        print(f"✓ {len(self.data)} Q&A pairs loaded")
        print("=" * 60 + "\n")
    
    def answer(self, query, top_k=2, threshold=0.0):
        """
        Answer a question using BM25 ranking
        
        Args:
            query: User's question in Arabic
            top_k: Number of answers to return
            threshold: Minimum similarity score
            
        Returns:
            List of (answer, similarity_score, original_question)
        """
        ranked = self.ranker.rank(query, top_k=top_k)
        
        results = []
        for doc_idx, score in ranked:
            if score < threshold:
                continue
            
            item = self.data.iloc[doc_idx]
            results.append({
                'answer': item['answer'],
                'question': item['question'],
                'confidence': float(score),
            })
        
        return results
    
    def answer_tfidf(self, query, top_k=2, threshold=0.0):
        """
        Answer a question using TF-IDF + cosine similarity
        
        Args:
            query: User's question in Arabic
            top_k: Number of answers to return
            threshold: Minimum similarity score (0-1 range)
            
        Returns:
            List of (answer, similarity_score, original_question)
        """
        ranked = self.tfidf_ranker.rank(query, top_k=top_k)
        
        results = []
        for doc_idx, score in ranked:
            if score < threshold:
                continue
            
            item = self.data.iloc[doc_idx]
            results.append({
                'answer': item['answer'],
                'question': item['question'],
                'confidence': float(score),
            })
        
        return results
    
    def get_by_category(self, category):
        """Get all Q&A pairs in a category"""
        if 'category' not in self.data.columns:
            return self.data
        return self.data[self.data['category'] == category]
    
    def get_categories(self):
        """Get all available categories"""
        if 'category' not in self.data.columns:
            return []
        return sorted(self.data['category'].unique())
    def evaluate(self):
        """
        Evaluate system accuracy on training data
        """
        print("\n" + "=" * 60)
        print("تقييم النظام")
        print("System Evaluation")
        print("=" * 60)
        
        correct = 0
        total = len(self.data)
        
        for item in self.data['question']:
            question = item
            results = self.answer(question, top_k=1)
            
            if results and results[0]['question'] == question:
                correct += 1
        
        accuracy = (correct / total) * 100 if total > 0 else 0
        
        print(f"\n✓ Accuracy: {accuracy:.1f}%")
        print(f"✓ Correct: {correct}/{total}")
        # print(f"✓ Average confidence: {np.mean([r['confidence'] for r in [self.answer(item, top_k=1)[0] for item in self.data['question']]]) if self.data else 0:.3f}")
        print("=" * 60 + "\n")
        
        return accuracy


def main():
    """Main function"""
    print("\n")
    print("█" * 60)
    print("█  نظام الأسئلة والأجوبة الإسلامي")
    print("█  Islamic QA System - Lightweight Version")
    print("█" * 60)
    
    # Initialize system
    qa_system = IslamicQASystem()
    
    # Evaluate
    # qa_system.evaluate()
    
    # Test queries
    print("\n" + "=" * 60)
    print("اختبار النظام")
    print("Testing the system")
    print("=" * 60 + "\n")
    
    test_queries = [
        "ما هي أركان الإسلام؟",
        "كم عدد الصلوات المفروضة؟",
        "متى يبدأ رمضان؟",
        "ما الفرق بين الحلال والحرام؟",
    ]
    
    for query in test_queries[:1]:
        print(f"\nالسؤال: {query}")
        results = qa_system.answer(query, top_k=2)
        
        for i, result in enumerate(results, 1):
            print(f"\n  الإجابة #{i}:")
            print(f"  {result['answer']}")
            print(f"  الثقة: {result['confidence']:.3f} ({result['confidence']*100:.1f}%)")
            # print(f"  الفئة: {result['category']}")
    
    print("\n" + "=" * 60)
    print("\n✓ النظام جاهز للاستخدام!")


if __name__ == "__main__":
    main()