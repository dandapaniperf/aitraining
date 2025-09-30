import os
from sentence_transformers import SentenceTransformer
from supabase import create_client, Client
from dotenv import load_dotenv
import logging
from typing import List, Dict, Any
import numpy as np
import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataRetriever:
    def __init__(self, top_k: int = 5, similarity_threshold: float = 0.3):
        load_dotenv()
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.supabase = self._connect_supabase()
    
    def _connect_supabase(self) -> Client:
        try:
            supabase_url = os.getenv('SUPABASE_URL')
            supabase_key = os.getenv('SUPABASE_KEY')
            
            if not supabase_url or not supabase_key:
                raise ValueError("Supabase URL and key must be set in environment variables")
            
            supabase = create_client(supabase_url, supabase_key)
            logger.info("Connected to Supabase for retrieval")
            return supabase
        except Exception as e:
            logger.error(f"Failed to connect to Supabase: {e}")
            raise
    
    def embed_query(self, query: str) -> List[float]:
        return self.model.encode([query]).tolist()[0]
    
    def _parse_embedding(self, embedding_data) -> np.ndarray:
        try:
            if isinstance(embedding_data, str):
                # If it's a string, parse it as JSON
                embedding_list = json.loads(embedding_data)
            elif isinstance(embedding_data, list):
                # If it's already a list, use directly
                embedding_list = embedding_data
            else:
                raise ValueError(f"Unexpected embedding type: {type(embedding_data)}")
            
            # Convert to numpy array and ensure float32
            embedding_array = np.array(embedding_list, dtype=np.float32)
            
            # Validate the embedding
            if not np.issubdtype(embedding_array.dtype, np.number):
                raise ValueError("Embedding contains non-numeric values")
            
            if np.any(np.isnan(embedding_array)) or np.any(np.isinf(embedding_array)):
                raise ValueError("Embedding contains NaN or Inf values")
                
            return embedding_array
            
        except Exception as e:
            logger.error(f"Failed to parse embedding: {e}")
            logger.error(f"Embedding data type: {type(embedding_data)}")
            logger.error(f"Embedding data sample: {str(embedding_data)[:100]}...")
            raise
    
    def similarity_search(self, query_embedding: List[float]) -> List[Dict[str, Any]]:
        try:
            # Get all records
            response = self.supabase.table('embeddings') \
                .select('chunk_text, page_number, chunk_index, embedding') \
                .execute()
            
            if not response.data:
                logger.warning("No data in embeddings table")
                return []
            
            query_vec = np.array(query_embedding, dtype=np.float32)
            chunks_with_similarity = []
            
            valid_chunks = 0
            total_chunks = len(response.data)
            
            for row in response.data:
                try:
                    if not row['embedding']:
                        logger.debug("Skipping row with null embedding")
                        continue
                    
                    # Parse the embedding safely
                    chunk_vec = self._parse_embedding(row['embedding'])
                    
                    # Validate vector dimensions match
                    if query_vec.shape != chunk_vec.shape:
                        logger.warning(f"Dimension mismatch: query {query_vec.shape}, chunk {chunk_vec.shape}")
                        continue
                    
                    # Calculate cosine similarity with safety checks
                    query_norm = np.linalg.norm(query_vec)
                    chunk_norm = np.linalg.norm(chunk_vec)
                    
                    if query_norm == 0 or chunk_norm == 0:
                        logger.debug("Skipping zero vector")
                        continue
                    
                    cosine_sim = np.dot(query_vec, chunk_vec) / (query_norm * chunk_norm)
                    
                    # Ensure similarity is a valid number
                    if np.isnan(cosine_sim) or np.isinf(cosine_sim):
                        logger.debug("Invalid similarity score, skipping")
                        continue
                    
                    chunks_with_similarity.append({
                        'chunk_text': row['chunk_text'],
                        'page_number': row['page_number'],
                        'chunk_index': row['chunk_index'],
                        'similarity': float(cosine_sim)
                    })
                    valid_chunks += 1
                    
                except Exception as e:
                    logger.warning(f"Failed to process chunk {row.get('chunk_index', 'unknown')}: {e}")
                    continue
            
            logger.info(f"Processed {valid_chunks}/{total_chunks} valid chunks")
            
            # Filter by threshold and sort
            relevant_chunks = [chunk for chunk in chunks_with_similarity 
                             if chunk['similarity'] >= self.similarity_threshold]
            
            relevant_chunks.sort(key=lambda x: x['similarity'], reverse=True)
            top_chunks = relevant_chunks[:self.top_k]
            
            logger.info(f"Found {len(top_chunks)} relevant chunks after filtering")
            return top_chunks
            
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            return []
    
    def format_chunks(self, chunks: List[Dict[str, Any]]) -> List[str]:
        formatted_chunks = []
        for i, chunk in enumerate(chunks):
            if chunk['similarity'] > 0.5:
                formatted = f"Source {i+1} (Page {chunk['page_number']}, Similarity: {chunk['similarity']:.3f}): {chunk['chunk_text']}"
                formatted_chunks.append(formatted)
        return formatted_chunks
    
    def retrieve(self, query: str) -> List[str]:
        logger.info(f"Retrieving information for query: '{query}'")
        
        if not query.strip():
            logger.warning("Empty query provided")
            return []
        
        try:
            query_embedding = self.embed_query(query)
            logger.info(f"Generated query embedding with dimension: {len(query_embedding)}")
            
            relevant_chunks = self.similarity_search(query_embedding)
            formatted_chunks = self.format_chunks(relevant_chunks)
            
            logger.info(f"Retrieval completed successfully. Found {len(formatted_chunks)} chunks.")
            return formatted_chunks
            
        except Exception as e:
            logger.error(f"Retrieval process failed: {e}")
            return []

# Alternative optimized version using vector operations (if you have many embeddings)
class OptimizedDataRetriever(DataRetriever):
    def similarity_search(self, query_embedding: List[float]) -> List[Dict[str, Any]]:
        try:
            response = self.supabase.table('embeddings') \
                .select('chunk_text, page_number, chunk_index, embedding') \
                .execute()
            
            if not response.data:
                return []
            
            query_vec = np.array(query_embedding, dtype=np.float32)
            valid_data = []
            embeddings_list = []
            
            # First pass: collect valid embeddings
            for row in response.data:
                if row['embedding']:
                    try:
                        chunk_vec = self._parse_embedding(row['embedding'])
                        if chunk_vec.shape == query_vec.shape:
                            embeddings_list.append(chunk_vec)
                            valid_data.append(row)
                    except Exception as e:
                        logger.debug(f"Skipping invalid embedding: {e}")
                        continue
            
            if not embeddings_list:
                return []
            
            # Vectorized similarity calculation
            doc_vectors = np.array(embeddings_list)
            similarities = np.dot(doc_vectors, query_vec) / (
                np.linalg.norm(doc_vectors, axis=1) * np.linalg.norm(query_vec)
            )
            
            # Create results
            chunks_with_similarity = []
            for i, similarity in enumerate(similarities):
                if not np.isnan(similarity) and not np.isinf(similarity):
                    chunks_with_similarity.append({
                        'chunk_text': valid_data[i]['chunk_text'],
                        'page_number': valid_data[i]['page_number'],
                        'chunk_index': valid_data[i]['chunk_index'],
                        'similarity': float(similarity)
                    })
            
            # Filter and sort
            relevant_chunks = [chunk for chunk in chunks_with_similarity 
                             if chunk['similarity'] >= self.similarity_threshold]
            relevant_chunks.sort(key=lambda x: x['similarity'], reverse=True)
            
            return relevant_chunks[:self.top_k]
            
        except Exception as e:
            logger.error(f"Optimized similarity search failed: {e}")
            return []

if __name__ == "__main__":
    # Test with detailed debugging
    retriever = DataRetriever()
    test_query = "What is RAG?"
    
    print("Testing retrieval system...")
    results = retriever.retrieve(test_query)
    
    print(f"Found {len(results)} results for query: '{test_query}'")
    for i, result in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        print(result)