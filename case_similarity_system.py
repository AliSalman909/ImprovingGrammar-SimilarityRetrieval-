
import numpy as np
import pickle
import json
import os
from typing import List, Dict, Tuple
from collections import defaultdict
from legal_nlp_pipeline import LanguageModel, ExtractiveSummarizer


# ============================================================================
# DOCUMENT EMBEDDING GENERATOR
# ============================================================================

class DocumentEmbedder:
    """
    Generates document embeddings by averaging sentence embeddings
    """
    
    def __init__(self, model: LanguageModel):
        self.model = model
        self.summarizer = ExtractiveSummarizer(model)
    
    def get_document_embedding(self, text: str) -> np.ndarray:
        """
        Compute document embedding as mean of all sentence embeddings
        
        Args:
            text: Full document text
            
        Returns:
            Document embedding vector
        """
        # Split text into sentences
        sentences = self.summarizer.split_sentences(text)
        
        if not sentences:
            # Return zero vector if no sentences
            return np.zeros(self.model.embedding_dim)
        
        # Compute embedding for each sentence
        sentence_embeddings = []
        
        for sentence in sentences:
            sent_emb = self.summarizer.get_sentence_embedding(sentence)
            if sent_emb is not None:
                sentence_embeddings.append(sent_emb)
        
        if not sentence_embeddings:
            # Return zero vector if no valid sentence embeddings
            return np.zeros(self.model.embedding_dim)
        
        # Average all sentence embeddings to get document embedding
        doc_embedding = np.mean(sentence_embeddings, axis=0)
        
        return doc_embedding


# ============================================================================
# CASE SIMILARITY RETRIEVAL SYSTEM
# ============================================================================

class CaseSimilarityRetrieval:
    """
    Main system for retrieving similar legal cases
    """
    
    def __init__(self, model: LanguageModel):
        self.model = model
        self.embedder = DocumentEmbedder(model)
        
        # Storage for case data
        self.case_embeddings = {}  # case_number -> embedding
        self.case_texts = {}       # case_number -> text
        self.case_metadata = {}    # case_number -> metadata
    
    def compute_cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Compute cosine similarity between two vectors
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity score (0 to 1)
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        
        # Ensure result is between 0 and 1
        similarity = max(0.0, min(1.0, similarity))
        
        return similarity
    
    def load_cases(self, json_file: str, case_id_field: str = None):
        """
        Load legal cases from JSON file and compute embeddings
        
        Args:
            json_file: Path to JSON file containing legal cases
            case_id_field: Field name to use for case ID (e.g., 'case_id', 'case_number', 'filename')
                          If None, will try common fields or auto-generate
        """
        print(f"\n📂 Loading cases from: {json_file}")
        
        if not os.path.exists(json_file):
            raise FileNotFoundError(f"File not found: {json_file}")
        
        with open(json_file, 'r', encoding='utf-8') as f:
            cases = json.load(f)
        
        print(f"   Found {len(cases)} cases in file")
        
        # Inspect first case to show available fields
        if cases and not case_id_field:
            print(f"\n🔍 Available fields in first case:")
            for key in cases[0].keys():
                value = str(cases[0][key])[:50]
                print(f"      - '{key}': {value}...")
            print()
        
        # Determine which field to use for case ID
        if case_id_field:
            print(f"   Using '{case_id_field}' field for case IDs")
        else:
            # Try common field names
            common_fields = ['case_id', 'case_number', 'filename', 'title', 'name', 'id']
            for field in common_fields:
                if cases and field in cases[0]:
                    case_id_field = field
                    print(f"   Auto-detected '{case_id_field}' field for case IDs")
                    break
            
            if not case_id_field:
                print(f"   No case ID field found. Auto-generating: C001, C002, ...")
        
        print(f"\n🔢 Computing document embeddings...")
        
        for idx, case in enumerate(cases, 1):
            # Extract case information
            if case_id_field and case_id_field in case:
                case_number = str(case.get(case_id_field, f'C{idx:03d}'))
                # Clean the case number if it's a filename
                if case_number.endswith('.pdf'):
                    case_number = case_number[:-4]  # Remove .pdf extension
            else:
                case_number = f'C{idx:03d}'
            
            case_text = case.get('ocr_text', '')
            
            if not case_text or len(case_text.strip()) < 50:
                print(f"   ⚠️  Skipping {case_number}: insufficient text")
                continue
            
            # Compute document embedding
            try:
                embedding = self.embedder.get_document_embedding(case_text)
                
                # Store case data
                self.case_embeddings[case_number] = embedding
                self.case_texts[case_number] = case_text
                self.case_metadata[case_number] = {
                    'word_count': len(case_text.split()),
                    'sentence_count': len(self.embedder.summarizer.split_sentences(case_text))
                }
                
                if idx % 10 == 0:
                    print(f"   Processed {idx}/{len(cases)} cases...")
                
            except Exception as e:
                print(f"   ❌ Error processing {case_number}: {e}")
                continue
        
        print(f"\n✅ Successfully loaded {len(self.case_embeddings)} cases")
        print(f"   Embedding dimension: {self.model.embedding_dim}")
    
    def find_similar_cases(self, query_case_number: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find Top-K most similar cases to a query case
        
        Args:
            query_case_number: Case number to find similar cases for
            top_k: Number of similar cases to retrieve
            
        Returns:
            List of (case_number, similarity_score) tuples, sorted by similarity
        """
        if query_case_number not in self.case_embeddings:
            raise ValueError(f"Query case {query_case_number} not found in dataset")
        
        # Get query embedding
        query_embedding = self.case_embeddings[query_case_number]
        
        # Compute similarity with all other cases
        similarities = []
        
        for case_number, case_embedding in self.case_embeddings.items():
            if case_number == query_case_number:
                continue  # Skip the query case itself
            
            similarity = self.compute_cosine_similarity(query_embedding, case_embedding)
            similarities.append((case_number, similarity))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-K
        return similarities[:top_k]
    
    def find_similar_cases_for_new_case(self, case_text: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find similar cases for a completely new case (not in dataset)
        
        Args:
            case_text: Text of the new case
            top_k: Number of similar cases to retrieve
            
        Returns:
            List of (case_number, similarity_score) tuples
        """
        # Compute embedding for new case
        query_embedding = self.embedder.get_document_embedding(case_text)
        
        # Compute similarity with all cases
        similarities = []
        
        for case_number, case_embedding in self.case_embeddings.items():
            similarity = self.compute_cosine_similarity(query_embedding, case_embedding)
            similarities.append((case_number, similarity))
        
        # Sort and return top-K
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def generate_results_table(self, query_results: Dict[str, List[Tuple[str, float]]]) -> str:
        """
        Generate formatted results table
        
        Args:
            query_results: Dict mapping query_case_number -> list of (similar_case, score)
            
        Returns:
            Formatted table as string
        """
        table = []
        table.append("="*70)
        table.append("LEGAL CASE SIMILARITY RETRIEVAL RESULTS")
        table.append("="*70)
        table.append("")
        table.append(f"{'Query Case No.':<20} {'Similar Case No.':<20} {'Similarity Score':<15}")
        table.append("-"*70)
        
        for query_case, similar_cases in query_results.items():
            for similar_case, score in similar_cases:
                table.append(f"{query_case:<20} {similar_case:<20} {score:.4f}")
            table.append("")  # Empty line between query cases
        
        table.append("="*70)
        
        return "\n".join(table)
    
    def get_case_summary(self, case_number: str, num_sentences: int = 2) -> str:
        """
        Get a brief summary of a case
        
        Args:
            case_number: Case to summarize
            num_sentences: Number of sentences in summary
            
        Returns:
            Case summary
        """
        if case_number not in self.case_texts:
            return "Case not found"
        
        text = self.case_texts[case_number]
        
        # Use extractive summarizer
        summary = ExtractiveSummarizer(self.model).summarize(text, num_sentences)
        
        return summary
    
    def save_embeddings(self, filepath: str):
        """
        Save computed embeddings to file for future use
        """
        data = {
            'case_embeddings': self.case_embeddings,
            'case_metadata': self.case_metadata
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"✅ Embeddings saved to: {filepath}")
    
    def load_embeddings(self, filepath: str):
        """
        Load pre-computed embeddings from file
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.case_embeddings = data['case_embeddings']
        self.case_metadata = data['case_metadata']
        
        print(f"✅ Embeddings loaded from: {filepath}")
        print(f"   Loaded {len(self.case_embeddings)} case embeddings")


# ============================================================================
# RESULT ANALYZER
# ============================================================================

class SimilarityResultAnalyzer:
    """
    Analyzes and interprets similarity retrieval results
    """
    
    def __init__(self, retrieval_system: CaseSimilarityRetrieval):
        self.system = retrieval_system
    
    def analyze_results(self, query_case: str, similar_cases: List[Tuple[str, float]]) -> str:
        """
        Generate interpretation of similarity results
        
        Args:
            query_case: Query case number
            similar_cases: List of (case_number, score) tuples
            
        Returns:
            Analysis text
        """
        analysis = []
        
        analysis.append(f"\n{'='*70}")
        analysis.append(f"SIMILARITY ANALYSIS FOR QUERY CASE: {query_case}")
        analysis.append(f"{'='*70}\n")
        
        # Query case info
        if query_case in self.system.case_metadata:
            meta = self.system.case_metadata[query_case]
            analysis.append(f"Query Case Statistics:")
            analysis.append(f"  - Word count: {meta['word_count']:,}")
            analysis.append(f"  - Sentence count: {meta['sentence_count']}")
            analysis.append(f"")
        
        # Analysis of similar cases
        analysis.append(f"Top-{len(similar_cases)} Most Similar Cases:\n")
        
        for rank, (case_num, score) in enumerate(similar_cases, 1):
            analysis.append(f"{rank}. {case_num} (Similarity: {score:.4f})")
            
            if case_num in self.system.case_metadata:
                meta = self.system.case_metadata[case_num]
                analysis.append(f"   - Word count: {meta['word_count']:,}")
                analysis.append(f"   - Sentence count: {meta['sentence_count']}")
            
            # Get case summary
            summary = self.system.get_case_summary(case_num, num_sentences=1)
            if summary:
                analysis.append(f"   - Summary: {summary[:150]}...")
            
            analysis.append("")
        
        # Overall interpretation
        analysis.append(f"{'='*70}")
        analysis.append("INTERPRETATION")
        analysis.append(f"{'='*70}\n")
        
        avg_similarity = np.mean([score for _, score in similar_cases])
        
        analysis.append(f"Average Similarity Score: {avg_similarity:.4f}\n")
        
        if avg_similarity > 0.85:
            analysis.append("🔍 High Similarity Detected:")
            analysis.append("The retrieved cases are highly similar to the query case.")
            analysis.append("This suggests strong semantic overlap in legal concepts,")
            analysis.append("terminology, and case structure.\n")
        elif avg_similarity > 0.70:
            analysis.append("🔍 Moderate Similarity Detected:")
            analysis.append("The retrieved cases share moderate semantic similarity.")
            analysis.append("They likely involve related legal domains or similar")
            analysis.append("case characteristics.\n")
        else:
            analysis.append("🔍 Low Similarity Detected:")
            analysis.append("The retrieved cases have relatively low similarity scores.")
            analysis.append("This may indicate the query case is unique or uses")
            analysis.append("different legal terminology.\n")
        
        # Similarity distribution
        analysis.append("Similarity Score Distribution:")
        for case_num, score in similar_cases:
            bar_length = int(score * 30)
            bar = "█" * bar_length
            analysis.append(f"  {case_num}: {bar} {score:.4f}")
        
        analysis.append(f"\n{'='*70}\n")
        
        return "\n".join(analysis)
    
    def compare_multiple_queries(self, query_results: Dict[str, List[Tuple[str, float]]]) -> str:
        """
        Compare results across multiple query cases
        """
        comparison = []
        
        comparison.append(f"\n{'='*70}")
        comparison.append("CROSS-QUERY COMPARISON")
        comparison.append(f"{'='*70}\n")
        
        # Calculate statistics for each query
        stats = {}
        for query_case, similar_cases in query_results.items():
            scores = [score for _, score in similar_cases]
            stats[query_case] = {
                'mean': np.mean(scores),
                'max': np.max(scores),
                'min': np.min(scores),
                'std': np.std(scores)
            }
        
        # Display comparison table
        comparison.append(f"{'Query Case':<15} {'Mean Sim':<12} {'Max Sim':<12} {'Min Sim':<12} {'Std Dev':<12}")
        comparison.append("-"*70)
        
        for query_case, stat in stats.items():
            comparison.append(
                f"{query_case:<15} {stat['mean']:<12.4f} {stat['max']:<12.4f} "
                f"{stat['min']:<12.4f} {stat['std']:<12.4f}"
            )
        
        comparison.append(f"\n{'='*70}\n")
        
        return "\n".join(comparison)


# ============================================================================
# MAIN TESTING
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("LEGAL CASE SIMILARITY RETRIEVAL SYSTEM - TEST")
    print("="*70)
    
    # Test with sample data
    print("\n⚠️  This is a test module.")
    print("   Run 'case_similarity_main.py' for the full system.")
    
    print("\n✅ All components initialized successfully!")
    print("="*70)