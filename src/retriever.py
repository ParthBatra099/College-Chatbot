"""
FAISS-based Document Retriever for JIIT Chatbot
Handles semantic search and retrieval of relevant Q&A pairs from the database
"""

import os
import pickle
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from sentence_transformers import SentenceTransformer
import faiss


class DocumentRetriever:
    """
    FAISS-based document retriever for semantic search
    Converts questions and answers to embeddings and finds similar matches
    """
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize the document retriever
        
        Args:
            embedding_model: Name of the sentence-transformers model to use
        """
        self.embedding_model_name = embedding_model
        self.embedding_model = None
        self.index = None
        self.documents = []
        self.qa_pairs = []
        self.index_path = "faiss_index"
        self.is_initialized = False
        
    def initialize(self, qa_pairs: List[Dict[str, Any]]) -> bool:
        """
        Initialize FAISS index with Q&A pairs
        
        Args:
            qa_pairs: List of dictionaries with 'question' and 'answer' keys
            
        Returns:
            True if successful, False otherwise
        """
        print("🔄 Initializing FAISS retriever...")
        
        if not qa_pairs:
            print("❌ No Q&A pairs provided")
            return False
        
        self.qa_pairs = qa_pairs
        
        try:
            # Load the embedding model
            print(f"   Loading embedding model: {self.embedding_model_name}")
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            
            # Prepare documents for embedding (combine question and answer)
            self.documents = self._prepare_documents(qa_pairs)
            
            # Create embeddings
            print("   Creating embeddings for documents...")
            embeddings = self.embedding_model.encode(self.documents, show_progress_bar=True)
            
            # Build FAISS index
            dimension = embeddings.shape[1]
            print(f"   Building FAISS index (dimension: {dimension})...")
            self.index = faiss.IndexFlatL2(dimension)
            self.index.add(embeddings.astype('float32'))
            
            self.is_initialized = True
            print(f"✅ FAISS retriever ready with {self.index.ntotal} vectors")
            return True
            
        except Exception as e:
            print(f"❌ Failed to initialize retriever: {e}")
            self.is_initialized = False
            return False
    
    def _prepare_documents(self, qa_pairs: List[Dict[str, Any]]) -> List[str]:
        """
        Prepare documents for embedding by combining question and answer
        
        Args:
            qa_pairs: List of Q&A dictionaries
            
        Returns:
            List of document strings
        """
        documents = []
        for qa in qa_pairs:
            # Combine question and answer for better semantic matching
            doc = f"Question: {qa['question']}\nAnswer: {qa['answer']}"
            documents.append(doc)
        return documents
    
    def retrieve(self, query: str, top_k: int = 3) -> str:
        """
        Retrieve top-k relevant documents for a query
        
        Args:
            query: User's question string
            top_k: Number of results to return
            
        Returns:
            Formatted string of relevant contexts
        """
        if not self.is_initialized:
            print("⚠️ Retriever not initialized. Call initialize() first.")
            return ""
        
        if not query or not query.strip():
            return ""
        
        try:
            # Create query embedding
            query_embedding = self.embedding_model.encode([query.lower().strip()])
            
            # Search FAISS index
            distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
            
            # Collect results with scores
            results = []
            for i, idx in enumerate(indices[0]):
                if idx >= 0 and idx < len(self.qa_pairs):
                    similarity = 1 / (1 + distances[0][i])
                    results.append((idx, similarity))
            
            # Format the retrieved contexts
            contexts = self._format_results(results)
            
            # Log retrieval quality
            if results:
                avg_score = sum(s[1] for s in results) / len(results)
                print(f"   📊 Retrieved {len(results)} documents (avg similarity: {avg_score:.2f})")
            
            return contexts
            
        except Exception as e:
            print(f"❌ Retrieval error: {e}")
            return ""
    
    def retrieve_with_scores(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """
        Retrieve top-k documents with their similarity scores
        
        Args:
            query: User's question string
            top_k: Number of results to return
            
        Returns:
            List of tuples (qa_pair, similarity_score)
        """
        if not self.is_initialized:
            return []
        
        try:
            query_embedding = self.embedding_model.encode([query.lower().strip()])
            distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
            
            results = []
            for i, idx in enumerate(indices[0]):
                if idx >= 0 and idx < len(self.qa_pairs):
                    similarity = 1 / (1 + distances[0][i])
                    results.append((self.qa_pairs[idx], similarity))
            
            return results
            
        except Exception as e:
            print(f"❌ Retrieval error: {e}")
            return []
    
    # ============================================
    # ADD THIS METHOD - FIXES THE ERROR
    # ============================================
    
    def retrieve_with_distances(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """
        Retrieve top-k documents with raw distances (not normalized)
        Used by the hybrid retriever for reranking
        
        Args:
            query: User's question string
            top_k: Number of results to return
            
        Returns:
            List of tuples (qa_pair, distance)
        """
        if not self.is_initialized:
            return []
        
        if not query or not query.strip():
            return []
        
        try:
            # Create query embedding
            query_embedding = self.embedding_model.encode([query.lower().strip()])
            
            # Search FAISS index
            distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
            
            # Collect results with raw distances
            results = []
            for i, idx in enumerate(indices[0]):
                if idx >= 0 and idx < len(self.qa_pairs):
                    results.append((self.qa_pairs[idx], float(distances[0][i])))
            
            return results
            
        except Exception as e:
            print(f"❌ Retrieval error: {e}")
            return []
    
    def _format_results(self, results: List[Tuple[int, float]]) -> str:
        """
        Format retrieved results into a readable context string
        
        Args:
            results: List of (index, score) tuples
            
        Returns:
            Formatted context string
        """
        contexts = []
        
        for idx, score in results:
            qa = self.qa_pairs[idx]
            
            # Format each result
            context = f"""📌 Question: {qa['question']}
📝 Answer: {qa['answer']}
📂 Category: {qa.get('category', 'general')}
⭐ Relevance: {score:.2%}"""
            
            contexts.append(context)
        
        return "\n\n---\n\n".join(contexts)
    
    def get_best_match(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Get the single best matching Q&A pair
        
        Args:
            query: User's question string
            
        Returns:
            Best matching Q&A dictionary or None
        """
        results = self.retrieve_with_scores(query, top_k=1)
        if results:
            return results[0][0]
        return None
    
    def search_by_keyword(self, keyword: str) -> List[Dict[str, Any]]:
        """
        Simple keyword-based search (fallback when FAISS is not available)
        
        Args:
            keyword: Search keyword
            
        Returns:
            List of matching Q&A pairs
        """
        keyword_lower = keyword.lower()
        results = []
        
        for qa in self.qa_pairs:
            if (keyword_lower in qa['question'].lower() or 
                keyword_lower in qa['answer'].lower()):
                results.append(qa)
        
        return results
    
    def batch_retrieve(self, queries: List[str], top_k: int = 3) -> List[str]:
        """
        Retrieve documents for multiple queries (batch processing)
        
        Args:
            queries: List of user questions
            top_k: Number of results per query
            
        Returns:
            List of context strings
        """
        contexts = []
        for query in queries:
            context = self.retrieve(query, top_k)
            contexts.append(context)
        return contexts
    
    def save_index(self, path: str = None) -> bool:
        """
        Save FAISS index to disk for faster loading
        
        Args:
            path: Directory path to save the index
            
        Returns:
            True if successful, False otherwise
        """
        if not self.is_initialized:
            print("❌ Cannot save: Index not initialized")
            return False
        
        save_path = path or self.index_path
        
        try:
            os.makedirs(save_path, exist_ok=True)
            
            # Save FAISS index
            faiss.write_index(self.index, f"{save_path}/index.faiss")
            
            # Save documents and Q&A pairs
            with open(f"{save_path}/documents.pkl", 'wb') as f:
                pickle.dump(self.documents, f)
            
            with open(f"{save_path}/qa_pairs.pkl", 'wb') as f:
                pickle.dump(self.qa_pairs, f)
            
            print(f"✅ Index saved to {save_path}")
            return True
            
        except Exception as e:
            print(f"❌ Failed to save index: {e}")
            return False
    
    def load_index(self, path: str = None) -> bool:
        """
        Load FAISS index from disk
        
        Args:
            path: Directory path to load the index from
            
        Returns:
            True if successful, False otherwise
        """
        load_path = path or self.index_path
        
        try:
            # Load FAISS index
            index_file = f"{load_path}/index.faiss"
            if not os.path.exists(index_file):
                print(f"⚠️ Index file not found: {index_file}")
                return False
            
            self.index = faiss.read_index(index_file)
            
            # Load documents and Q&A pairs
            with open(f"{load_path}/documents.pkl", 'rb') as f:
                self.documents = pickle.load(f)
            
            with open(f"{load_path}/qa_pairs.pkl", 'rb') as f:
                self.qa_pairs = pickle.load(f)
            
            # Load embedding model
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            self.is_initialized = True
            
            print(f"✅ Index loaded from {load_path} ({self.index.ntotal} vectors)")
            return True
            
        except Exception as e:
            print(f"❌ Failed to load index: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get retriever statistics
        
        Returns:
            Dictionary with statistics
        """
        return {
            'initialized': self.is_initialized,
            'num_documents': len(self.qa_pairs) if self.qa_pairs else 0,
            'index_size': self.index.ntotal if self.index else 0,
            'embedding_model': self.embedding_model_name,
            'categories': list(set(qa.get('category', 'general') for qa in self.qa_pairs)) if self.qa_pairs else []
        }
    
    def add_documents(self, new_qa_pairs: List[Dict[str, Any]]) -> bool:
        """
        Add new documents to the index (incremental update)
        
        Args:
            new_qa_pairs: List of new Q&A pairs to add
            
        Returns:
            True if successful, False otherwise
        """
        if not self.is_initialized:
            print("❌ Cannot add: Retriever not initialized")
            return False
        
        try:
            # Add to existing Q&A pairs
            self.qa_pairs.extend(new_qa_pairs)
            
            # Prepare new documents
            new_documents = self._prepare_documents(new_qa_pairs)
            self.documents.extend(new_documents)
            
            # Create embeddings for new documents
            new_embeddings = self.embedding_model.encode(new_documents)
            
            # Add to existing FAISS index
            self.index.add(new_embeddings.astype('float32'))
            
            print(f"✅ Added {len(new_qa_pairs)} new documents. Total: {self.index.ntotal}")
            return True
            
        except Exception as e:
            print(f"❌ Failed to add documents: {e}")
            return False
    
    def search_by_category(self, category: str) -> List[Dict[str, Any]]:
        """
        Search documents by category
        
        Args:
            category: Category name to filter by
            
        Returns:
            List of Q&A pairs in that category
        """
        results = []
        for qa in self.qa_pairs:
            if qa.get('category', '').lower() == category.lower():
                results.append(qa)
        return results
    
    def print_summary(self):
        """Print a summary of the retriever for debugging"""
        print("\n" + "="*60)
        print("📊 RETRIEVER SUMMARY")
        print("="*60)
        print(f"Initialized: {self.is_initialized}")
        print(f"Embedding Model: {self.embedding_model_name}")
        print(f"Total Documents: {len(self.qa_pairs)}")
        
        if self.index:
            print(f"FAISS Index Size: {self.index.ntotal}")
        
        # Category distribution
        if self.qa_pairs:
            categories = {}
            for qa in self.qa_pairs:
                cat = qa.get('category', 'general')
                categories[cat] = categories.get(cat, 0) + 1
            
            print("\n📂 Category Distribution:")
            for cat, count in sorted(categories.items()):
                print(f"   {cat}: {count} questions")
        
        print("="*60)


# ============================================
# For testing the DocumentRetriever
# ============================================

if __name__ == "__main__":
    print("Testing Document Retriever...")
    print("-" * 40)
    
    # Sample Q&A pairs for testing
    sample_qa_pairs = [
        {
            'question': 'What is the fee for BTech CSE?',
            'answer': 'BTech CSE fee is INR 2.5 lakh per year.',
            'category': 'fee'
        },
        {
            'question': 'What is the JEE cutoff for CSE?',
            'answer': 'JEE cutoff for CSE is 15,000-18,000 rank.',
            'category': 'admission'
        },
        {
            'question': 'Is hostel compulsory?',
            'answer': 'Yes, hostel is compulsory for first-year students.',
            'category': 'hostel'
        },
        {
            'question': 'What is the average placement package?',
            'answer': 'Average placement package is 8.5 LPA.',
            'category': 'placement'
        }
    ]
    
    # Create retriever instance
    retriever = DocumentRetriever()
    
    # Initialize with sample data
    retriever.initialize(sample_qa_pairs)
    
    # Test retrieve_with_distances
    if retriever.is_initialized:
        results = retriever.retrieve_with_distances("What is the fee?", top_k=2)
        print(f"\n✅ retrieve_with_distances test: {len(results)} results found")
        
        for qa, distance in results:
            print(f"   Question: {qa['question']}")
            print(f"   Distance: {distance:.4f}")
    
    # Print summary
    retriever.print_summary()
    
    print("\n✅ Document Retriever test complete!")