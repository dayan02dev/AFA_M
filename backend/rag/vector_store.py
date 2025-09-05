import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import chromadb
from chromadb.config import Settings
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from dotenv import load_dotenv

load_dotenv()

class VectorStoreManager:
    """Manage vector store for IAP 4303 documents"""
    
    def __init__(self, persist_directory: str = "/app/backend/rag/vectorstore"):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize embeddings
        self.embeddings = self._initialize_embeddings()
        self.vector_store = None
        
    def _initialize_embeddings(self):
        """Initialize embedding model"""
        try:
            # Try OpenAI embeddings first
            openai_api_key = os.environ.get('OPENAI_API_KEY')
            if openai_api_key:
                embedding_model = os.environ.get('EMBEDDING_MODEL', 'text-embedding-3-large')
                self.logger.info(f"Using OpenAI embeddings: {embedding_model}")
                return OpenAIEmbeddings(
                    model=embedding_model,
                    openai_api_key=openai_api_key
                )
            else:
                # Fallback to sentence transformers
                self.logger.info("Using SentenceTransformer embeddings")
                return SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
                
        except Exception as e:
            self.logger.warning(f"Failed to initialize OpenAI embeddings: {e}")
            # Fallback to sentence transformers
            self.logger.info("Fallback to SentenceTransformer embeddings")
            return SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    
    def create_vector_store(self, documents: List[Document]) -> Chroma:
        """
        Create vector store from documents
        
        Args:
            documents: List of documents to index
            
        Returns:
            Chroma vector store
        """
        try:
            self.logger.info(f"Creating vector store with {len(documents)} documents")
            
            # Create Chroma vector store
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=str(self.persist_directory),
                collection_name="iap_4303_collection"
            )
            
            # Persist the vector store
            self.vector_store.persist()
            
            self.logger.info(f"Vector store created and persisted to {self.persist_directory}")
            return self.vector_store
            
        except Exception as e:
            self.logger.error(f"Error creating vector store: {str(e)}")
            raise
    
    def load_vector_store(self) -> Optional[Chroma]:
        """
        Load existing vector store from disk
        
        Returns:
            Chroma vector store if exists, None otherwise
        """
        try:
            if not self.persist_directory.exists():
                self.logger.info("No existing vector store found")
                return None
            
            # Check if collection exists
            collection_path = self.persist_directory / "chroma.sqlite3"
            if not collection_path.exists():
                self.logger.info("No existing collection found")
                return None
            
            self.logger.info(f"Loading vector store from {self.persist_directory}")
            
            self.vector_store = Chroma(
                persist_directory=str(self.persist_directory),
                embedding_function=self.embeddings,
                collection_name="iap_4303_collection"
            )
            
            # Test the vector store
            collection = self.vector_store._collection
            count = collection.count()
            
            self.logger.info(f"Loaded vector store with {count} documents")
            return self.vector_store
            
        except Exception as e:
            self.logger.warning(f"Error loading vector store: {str(e)}")
            return None
    
    def get_retriever(self, search_type: str = "similarity", k: int = 3):
        """
        Get retriever from vector store
        
        Args:
            search_type: Type of search ('similarity', 'mmr')
            k: Number of documents to retrieve
            
        Returns:
            Vector store retriever
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        return self.vector_store.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k}
        )
    
    def similarity_search(self, query: str, k: int = 3) -> List[Document]:
        """
        Perform similarity search
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of relevant documents
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        return self.vector_store.similarity_search(query, k=k)
    
    def similarity_search_with_score(self, query: str, k: int = 3) -> List[tuple]:
        """
        Perform similarity search with relevance scores
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of (document, score) tuples
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        return self.vector_store.similarity_search_with_score(query, k=k)