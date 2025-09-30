import logging
import sys
import os

# Add the parent directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_retrieval import DataRetriever
from model.model import summarize_chunks

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RAGPipeline:
    def __init__(self, top_k: int = 5, model_name: str = "gemma3:4b"):
        self.retriever = DataRetriever(top_k=top_k)
        self.model_name = model_name
    
    def query(self, user_query: str) -> str:
        logger.info(f"Processing query: {user_query}")
        
        try:
            # Step 1: Retrieve relevant chunks
            relevant_chunks = self.retriever.retrieve(user_query)
            
            if not relevant_chunks:
                return "No relevant information found in the knowledge base."
            
            logger.info(f"Retrieved {len(relevant_chunks)} relevant chunks")
            
            # Step 2: Summarize using Ollama
            summary = summarize_chunks(relevant_chunks, self.model_name)
            
            return summary
            
        except Exception as e:
            logger.error(f"RAG pipeline failed: {e}")
            return f"Error processing your query: {str(e)}"

def main():
    try:
        pipeline = RAGPipeline()
        
        print("RAG Pipeline Ready! Type 'quit' to exit.")
        print("Models available: llama2:7b, gemma2:2b, mistral:7b, etc.")
        
        while True:
            user_query = input("\nEnter your question: ").strip()
            
            if user_query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not user_query:
                print("Please enter a valid question.")
                continue
            
            print("\nProcessing your query...")
            response = pipeline.query(user_query)
            print(f"\nResponse: {response}")
            
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
    except Exception as e:
        print(f"Pipeline initialization failed: {e}")

if __name__ == "__main__":
    main()