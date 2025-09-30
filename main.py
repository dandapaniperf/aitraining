import streamlit as st
import sys
import os
from dotenv import load_dotenv
import logging

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class StreamlitRAGApp:
    def __init__(self):
        self.setup_page_config()
    
    def setup_page_config(self):
        st.set_page_config(
            page_title="RAG Document Q&A",
            page_icon="📚",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    
    def setup_sidebar(self):
        st.sidebar.title("⚙️ Settings")
        
        # Model selection only
        model_options = ["gemma3:4b"]
        selected_model = st.sidebar.selectbox(
            "Select AI Model:",
            model_options,
            index=0,
            help="Choose which Ollama model to use for generating answers"
        )
        
        # System information
        st.sidebar.markdown("---")
        st.sidebar.subheader("ℹ️ About")
        st.sidebar.info(
            "This RAG system answers questions based solely on the pre-loaded PDF documents. "
            "It does not use external knowledge or pre-trained information beyond the provided context."
        )
        
        return selected_model
    
    def initialize_rag_pipeline(self, model_name):
        try:
            from data_retrieval import DataRetriever
            from model.model import answer_question
            
            # Use default parameters: top_k=5, similarity_threshold=0.3
            retriever = DataRetriever(top_k=5, similarity_threshold=0.3)
            
            return retriever, answer_question, model_name
            
        except ImportError as e:
            st.error(f"❌ Import error: {e}")
            st.info("Please check that all required modules are properly set up.")
            return None, None, None
        except Exception as e:
            st.error(f"❌ Failed to initialize RAG pipeline: {str(e)}")
            return None, None, None
    
    def display_chat_interface(self, retriever, answer_question, model_name):
        st.title("📚 Document Question & Answer System")
        st.markdown("Ask questions about your documents")
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        # Display chat messages from history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show retrieved chunks for assistant messages
                if message["role"] == "assistant" and "chunks" in message and st.session_state.get("show_sources", True):
                    with st.expander("📋 View Source Documents"):
                        for i, chunk in enumerate(message["chunks"]):
                            st.markdown(f"**Source {i+1}:** {chunk}")
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate assistant response
            with st.chat_message("assistant"):
                with st.spinner("🔍 Searching documents..."):
                    try:
                        # Retrieve relevant chunks
                        retrieved_chunks = retriever.retrieve(prompt)
                        
                        if not retrieved_chunks:
                            response = "I couldn't find any relevant information in the documents to answer your question."
                            chunks = []
                        else:
                            # Generate answer based on chunks
                            response = answer_question(prompt, retrieved_chunks, model_name)
                            chunks = retrieved_chunks
                        
                        # Display response
                        st.markdown(response)
                        
                        # Display retrieved chunks in expander if enabled
                        if chunks and st.session_state.get("show_sources", True):
                            with st.expander("📋 View Source Documents"):
                                for i, chunk in enumerate(chunks):
                                    st.markdown(f"**Source {i+1}:** {chunk}")
                        
                        # Add assistant response to chat history
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": response,
                            "chunks": chunks
                        })
                        
                    except Exception as e:
                        error_msg = f"❌ Error generating response: {str(e)}"
                        st.error(error_msg)
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": error_msg,
                            "chunks": []
                        })
    
    def display_database_status(self):
        try:
            from supabase import create_client
            import os
            
            supabase = create_client(
                os.getenv('SUPABASE_URL'),
                os.getenv('SUPABASE_KEY')
            )
            
            result = supabase.table('embeddings').select('id', count='exact').execute()
            chunk_count = result.count if hasattr(result, 'count') and result.count else 0
            
            st.sidebar.markdown("---")
            st.sidebar.subheader("📊 System Status")
            st.sidebar.metric("Documents in Database", chunk_count)
            
            # Add a clear chat button
            if st.sidebar.button("🗑️ Clear Chat History"):
                st.session_state.messages = []
                st.sidebar.success("Chat history cleared!")
            
            # Toggle for showing sources
            show_sources = st.sidebar.checkbox("Show Source Documents", value=True)
            st.session_state.show_sources = show_sources
            
        except Exception as e:
            st.sidebar.error(f"Database connection error: {str(e)}")
    
    def run(self):
        # Setup sidebar and get configuration
        model_name = self.setup_sidebar()
        
        # Display database status
        self.display_database_status()
        
        # Initialize RAG pipeline
        retriever, answer_question_func, model_name = self.initialize_rag_pipeline(model_name)
        
        if retriever and answer_question_func:
            # Display chat interface
            self.display_chat_interface(retriever, answer_question_func, model_name)
        else:
            st.error("Failed to initialize the RAG pipeline. Please check your configuration.")
            
            # Show troubleshooting tips
            with st.expander("🔧 Troubleshooting Tips"):
                st.markdown("""
                ### Common Issues and Solutions:

                1. **Database Connection**
                   - Ensure your `.env` file has correct Supabase credentials
                   - Check that the embeddings table exists in Supabase

                2. **Ollama Setup**
                   - Make sure Ollama is running: `ollama serve`
                   - Verify the selected model is downloaded: `ollama list`

                3. **PDF Documents**
                   - Ensure PDFs have been processed using the data injection script
                   - Run `python src/data_injection.py` to process documents

                4. **Dependencies**
                   - Install all requirements: `pip install -r requirements.txt`
                """)

def main():
    # Create and run the Streamlit app
    app = StreamlitRAGApp()
    app.run()

if __name__ == "__main__":
    main()