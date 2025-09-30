import requests
import logging
from dotenv import load_dotenv
from typing import List
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OllamaSummarizer:
    def __init__(self, model_name: str = "gemma3:4b", base_url: str = "http://localhost:11434"):
        load_dotenv()
        self.model_name = os.getenv('OLLAMA_MODEL')
        self.base_url = os.getenv('OLLAMA_API_ENDPOINT')
        self.instruction_prompt = """IMPORTANT: Summarize the input context specifically in relation to the user's question. Focus only on relevant details that help answer or clarify the question.

CONTEXT:
{context}

USER'S QUESTION: 
{question}

INSTRUCTIONS:
1. Read the user's question carefully and identify what information is needed from the context to address it.
2. Summarize only the parts of the context that are directly relevant to the question.
3. If the context contains enough information, provide a clear and concise summary that supports answering the question.
4. Do not include any information not present in the context.
5. Keep the summary factual, focused, and aligned with the user's question."""
    
    def generate_answer(self, question: str, chunks: List[str]) -> str:
        try:
            # Combine chunks into context
            context = "\n\n".join([f"Document excerpt {i+1}: {chunk}" for i, chunk in enumerate(chunks)])
            
            # Prepare the prompt with strict instructions
            full_prompt = self.instruction_prompt.format(
                context=context, 
                question=question
            )
            
            logger.info(f"Full Prompt: {full_prompt}.")
            
            # Make request to Ollama API
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": full_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,  # Low temperature for more deterministic responses
                        "top_p": 0.9,
                        "num_predict": 500  # Limit response length
                    }
                },
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                answer = result.get('response', '').strip()
                
                logger.info(f"Final Response: {answer}.")
                
                logger.info("Successfully generated context-based answer")
                return answer
                # Validate that the answer is based on context
                '''if self._validate_answer_context(answer, chunks):
                    logger.info("Successfully generated context-based answer")
                    return answer
                else:
                    logger.warning("Model may be hallucinating, returning safe response")
                    return self._get_safe_response(question, chunks)'''
                    
            else:
                error_msg = f"Ollama API error: {response.status_code} - {response.text}"
                logger.error(error_msg)
                return f"Error generating answer: {error_msg}"
                
        except requests.exceptions.Timeout:
            error_msg = "Ollama request timed out after 60 seconds"
            logger.error(error_msg)
            return f"Error: {error_msg}"
        except Exception as e:
            error_msg = f"Failed to connect to Ollama: {e}"
            logger.error(error_msg)
            return f"Error: {error_msg}. Please ensure Ollama is running."
    
    def _validate_answer_context(self, answer: str, chunks: List[str]) -> bool:
        if not chunks:
            return "cannot answer" in answer.lower() or "not available" in answer.lower()
        
        # Check if answer contains phrases indicating it's using context
        context_indicators = [
            "based on the provided",
            "according to the context",
            "the documents indicate",
            "cannot fully answer",
            "not contain information"
        ]
        
        answer_lower = answer.lower()
        return any(indicator in answer_lower for indicator in context_indicators)
    
    def _get_safe_response(self, question: str, chunks: List[str]) -> str:
        if not chunks:
            return "I cannot answer this question because no relevant documents were found in the knowledge base."
        
        # Check if chunks are relevant to the question
        question_keywords = set(question.lower().split())
        context_text = " ".join(chunks).lower()
        
        relevant_keywords = [kw for kw in question_keywords if kw in context_text and len(kw) > 3]
        
        if not relevant_keywords:
            return "The provided documents do not contain information relevant to this question."
        else:
            return "Based on the available documents, I can provide some information, but the context does not contain enough details to fully answer your question. Would you like me to share what I found from the documents?"

# Define the answer_question function that Streamlit expects
def answer_question(question: str, chunks: List[str], model_name: str = "gemma3:4b") -> str:
    summarizer = OllamaSummarizer(model_name)
    return summarizer.generate_answer(question, chunks)

# Also define summarize_chunks for backward compatibility
def summarize_chunks(chunks: List[str], model_name: str = "gemma3:4b") -> str:
    # For summarization, we'll use a different prompt
    summarizer = OllamaSummarizer(model_name)
    
    # Create a summarization prompt
    summarization_prompt = """Please summarize the following information in a concise manner:

{context}

Summary:"""
    
    context = "\n\n".join(chunks)
    full_prompt = summarization_prompt.format(context=context)
    
    try:
        response = requests.post(
            f"{summarizer.base_url}/api/generate",
            json={
                "model": summarizer.model_name,
                "prompt": full_prompt,
                "stream": False
            },
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            return result.get('response', '').strip()
        else:
            return "Error generating summary"
            
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    # Test with sample chunks
    test_question = "What is RAG and how does it work?"
    test_chunks = [
        "RAG stands for Retrieval-Augmented Generation. It combines retrieval models with generative models.",
        "The retrieval component finds relevant information from a knowledge base.",
        "The generation component uses this information to produce accurate and context-aware responses."
    ]
    
    answer = answer_question(test_question, test_chunks)
    print("Question:", test_question)
    print("Generated Answer:", answer)