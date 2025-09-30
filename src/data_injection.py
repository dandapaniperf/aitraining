import os
import pdfplumber
from sentence_transformers import SentenceTransformer
from supabase import create_client, Client
from dotenv import load_dotenv
import logging
from typing import List, Tuple
import uuid

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataInjector:
    def __init__(self):
        load_dotenv()
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.supabase = self._connect_supabase()
        
    def _connect_supabase(self) -> Client:
        try:
            supabase_url = os.getenv('SUPABASE_URL')
            supabase_key = os.getenv('SUPABASE_SERVICE_KEY')  # Use service key for admin operations
            
            if not supabase_url or not supabase_key:
                raise ValueError("Supabase URL and key must be set in environment variables")
            
            supabase = create_client(supabase_url, supabase_key)
            
            # Test connection
            response = supabase.table('embeddings').select('count', count='exact').limit(1).execute()
            logger.info("Successfully connected to Supabase")
            
            return supabase
        except Exception as e:
            logger.error(f"Failed to connect to Supabase: {e}")
            raise
    
    def create_table(self):
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS embeddings (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            chunk_text TEXT NOT NULL,
            embedding vector(384),
            page_number INTEGER,
            chunk_index INTEGER,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT TIMEZONE('utc' NOW())
        );
        
        -- Create index for vector similarity search
        CREATE INDEX IF NOT EXISTS embedding_vector_idx ON embeddings 
        USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
        """
        
        try:
            # Execute raw SQL to create table
            result = self.supabase.rpc('exec_sql', {'sql': create_table_sql}).execute()
            logger.info("Embeddings table created/verified successfully")
        except Exception as e:
            logger.warning(f"Table creation might require manual setup: {e}")
            logger.info("Please create the table manually in Supabase SQL editor with the provided SQL")
    
    def read_pdf(self, pdf_path: str) -> List[Tuple[int, str]]:
        try:
            pages_text = []
            
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    # Extract text with better layout preservation
                    text = page.extract_text()
                    
                    # If basic text extraction fails, try with layout preservation
                    if not text or len(text.strip()) < 10:
                        text = page.extract_text(layout=True)
                    
                    # Fallback: extract words and reconstruct text
                    if not text or len(text.strip()) < 10:
                        words = page.extract_words()
                        text = ' '.join(word['text'] for word in words)
                    
                    if text and text.strip():
                        pages_text.append((page_num, text.strip()))
                    else:
                        logger.warning(f"No text extracted from page {page_num}")
            
            logger.info(f"Successfully read {len(pages_text)} pages from PDF")
            return pages_text
        except Exception as e:
            logger.error(f"Failed to read PDF: {e}")
            raise
    
    def chunk_text(self, pages_text: List[Tuple[int, str]], chunk_size: int = 500, overlap: int = 50) -> List[Tuple[int, int, str]]:
        chunks = []
        
        for page_num, text in pages_text:
            # Clean and normalize text
            text = self.clean_text(text)
            
            # Split into sentences for better chunk boundaries (simple approach)
            sentences = self.split_into_sentences(text)
            
            current_chunk = ""
            sentence_index = 0
            
            while sentence_index < len(sentences):
                sentence = sentences[sentence_index]
                
                # If adding this sentence exceeds chunk size, save current chunk and start new one
                if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
                    chunks.append((page_num, len(chunks), current_chunk.strip()))
                    
                    # Start new chunk with overlap from previous chunk
                    overlap_sentences = self.split_into_sentences(current_chunk)[-2:]  # Last 2 sentences
                    current_chunk = ' '.join(overlap_sentences) + ' ' + sentence if overlap_sentences else sentence
                else:
                    current_chunk += ' ' + sentence if current_chunk else sentence
                
                sentence_index += 1
            
            # Don't forget the last chunk of the page
            if current_chunk.strip():
                chunks.append((page_num, len(chunks), current_chunk.strip()))
        
        logger.info(f"Created {len(chunks)} chunks from text")
        return chunks
    
    def clean_text(self, text: str) -> str:
        # Remove excessive whitespace
        text = ' '.join(text.split())
        
        # Remove page headers/footers (simple heuristic)
        lines = text.split('\n')
        if len(lines) > 3:
            # Remove first and last line if they are short (potential headers/footers)
            if len(lines[0]) < 100:
                lines = lines[1:]
            if len(lines[-1]) < 100:
                lines = lines[:-1]
        
        return '\n'.join(lines)
    
    def split_into_sentences(self, text: str) -> List[str]:
        import re
        
        # Basic sentence splitting on common sentence endings
        sentences = re.split(r'[.!?]+', text)
        
        # Filter out empty sentences and strip whitespace
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Add punctuation back
        sentences = [s + '.' for s in sentences if not s.endswith(('.', '!', '?'))]
        
        return sentences
    
    def generate_embeddings(self, chunks: List[Tuple[int, int, str]]) -> List[Tuple[str, List[float], int, int]]:
        texts = [chunk[2] for chunk in chunks]
        embeddings = self.model.encode(texts).tolist()
        
        chunk_data = []
        for (page_num, chunk_idx, text), embedding in zip(chunks, embeddings):
            chunk_data.append((text, embedding, page_num, chunk_idx))
        
        logger.info(f"Generated embeddings for {len(chunk_data)} chunks")
        return chunk_data
    
    def store_in_supabase(self, chunk_data: List[Tuple[str, List[float], int, int]]):
        try:
            # Prepare data for batch insertion
            records = []
            for text, embedding, page_num, chunk_idx in chunk_data:
                record = {
                    'chunk_text': text,
                    'embedding': embedding,
                    'page_number': page_num,
                    'chunk_index': chunk_idx
                }
                records.append(record)
            
            # Batch insert using Supabase (insert in batches to avoid timeout)
            batch_size = 50
            for i in range(0, len(records), batch_size):
                batch = records[i:i + batch_size]
                response = self.supabase.table('embeddings').insert(batch).execute()
                
                if hasattr(response, 'error') and response.error:
                    raise Exception(response.error)
                
                logger.info(f"Inserted batch {i//batch_size + 1}/{(len(records)-1)//batch_size + 1}")
            
            logger.info(f"Successfully stored {len(records)} chunks in Supabase")
            
        except Exception as e:
            logger.error(f"Failed to store data in Supabase: {e}")
            raise
    
    def run_pipeline(self, pdf_path: str):
        logger.info("Starting data injection pipeline")
        
        # Validate PDF file exists
        if not os.path.exists(pdf_path):
            logger.error(f"PDF file not found: {pdf_path}")
            return
        
        # Step 1: Create table (might need manual setup in Supabase)
        self.create_table()
        
        # Step 2: Read PDF
        pages_text = self.read_pdf(pdf_path)
        
        if not pages_text:
            logger.error("No text extracted from PDF")
            return
        
        # Step 3: Chunk text
        chunks = self.chunk_text(pages_text)
        
        if not chunks:
            logger.error("No chunks created from text")
            return
        
        # Step 4: Generate embeddings
        chunk_data = self.generate_embeddings(chunks)
        
        # Step 5: Store in Supabase
        self.store_in_supabase(chunk_data)
        
        logger.info("Data injection pipeline completed successfully")

if __name__ == "__main__":
    injector = DataInjector()
    injector.run_pipeline("data/ai_short_information.pdf")