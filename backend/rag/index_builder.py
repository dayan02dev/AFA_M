#!/usr/bin/env python3

import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from rag.document_loader import IAP4303Loader, DocumentChunker
from rag.vector_store import VectorStoreManager

load_dotenv()

class RAGIndexBuilder:
    """Build RAG index from IAP 4303 PDF"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.pdf_path = os.environ.get('IAP_PDF_PATH', '/app/resources/IAP_4303_6th_edition.pdf')
        self.vector_store_path = os.environ.get('VECTOR_STORE_PATH', '/app/backend/rag/vectorstore')
        
    def build_index(self, force_rebuild: bool = False):
        """
        Build the RAG index
        
        Args:
            force_rebuild: Whether to force rebuild even if index exists
        """
        try:
            self.logger.info("Starting RAG index building process")
            
            # Initialize vector store manager
            vector_manager = VectorStoreManager(self.vector_store_path)
            
            # Check if index already exists
            if not force_rebuild:
                existing_store = vector_manager.load_vector_store()
                if existing_store:
                    self.logger.info("Vector store already exists. Use force_rebuild=True to rebuild.")
                    return existing_store
            
            # Load documents from PDF
            self.logger.info(f"Loading documents from {self.pdf_path}")
            loader = IAP4303Loader(self.pdf_path)
            documents = loader.load_documents()
            
            if not documents:
                raise ValueError("No documents loaded from PDF")
            
            # Chunk documents for better retrieval
            self.logger.info("Chunking documents")
            chunker = DocumentChunker(chunk_size=1000, chunk_overlap=150)
            chunked_docs = chunker.chunk_documents(documents)
            
            self.logger.info(f"Created {len(chunked_docs)} document chunks")
            
            # Create vector store
            self.logger.info("Creating vector embeddings and building index")
            vector_store = vector_manager.create_vector_store(chunked_docs)
            
            self.logger.info("RAG index building completed successfully")
            return vector_store
            
        except Exception as e:
            self.logger.error(f"Error building RAG index: {str(e)}")
            raise

def main():
    """Main entry point for CLI usage"""
    import argparse
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    parser = argparse.ArgumentParser(description='Build RAG index from IAP 4303 PDF')
    parser.add_argument('--pdf', help='Path to IAP 4303 PDF file')
    parser.add_argument('--persist', help='Directory to persist vector store')
    parser.add_argument('--force-rebuild', action='store_true', help='Force rebuild even if index exists')
    
    args = parser.parse_args()
    
    # Override environment variables if provided
    if args.pdf:
        os.environ['IAP_PDF_PATH'] = args.pdf
    if args.persist:
        os.environ['VECTOR_STORE_PATH'] = args.persist
    
    try:
        builder = RAGIndexBuilder()
        vector_store = builder.build_index(force_rebuild=args.force_rebuild)
        
        print("✅ RAG index built successfully")
        
        # Test the index
        print("\n🧪 Testing index with sample query...")
        docs = vector_store.similarity_search("diabetes classification ground duty", k=2)
        
        for i, doc in enumerate(docs):
            print(f"\nResult {i+1}:")
            print(f"Page: {doc.metadata.get('page', 'N/A')}")
            print(f"Section: {doc.metadata.get('section', 'N/A')}")
            print(f"Content preview: {doc.page_content[:200]}...")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()