import os
import logging
from pathlib import Path
from typing import List, Dict, Any
import fitz  # PyMuPDF
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document

class IAP4303Loader:
    """Loader for IAP 4303 PDF document"""
    
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.logger = logging.getLogger(__name__)
        
    def load_documents(self) -> List[Document]:
        """
        Load and process the IAP 4303 PDF
        
        Returns:
            List of Document objects with page content and metadata
        """
        try:
            if not os.path.exists(self.pdf_path):
                raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
            
            documents = []
            doc = fitz.open(self.pdf_path)
            
            self.logger.info(f"Loading PDF with {len(doc)} pages")
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                
                # Skip pages with very little content
                if len(text.strip()) < 50:
                    continue
                
                # Clean up the text
                cleaned_text = self._clean_text(text)
                
                # Extract section information if possible
                section_info = self._extract_section_info(cleaned_text)
                
                # Create document with metadata
                document = Document(
                    page_content=cleaned_text,
                    metadata={
                        "page": page_num + 1,
                        "source": "IAP_4303_6th_edition",
                        "section": section_info.get("section", ""),
                        "heading": section_info.get("heading", ""),
                        "chapter": section_info.get("chapter", "")
                    }
                )
                
                documents.append(document)
            
            doc.close()
            self.logger.info(f"Loaded {len(documents)} document pages")
            return documents
            
        except Exception as e:
            self.logger.error(f"Error loading PDF: {str(e)}")
            raise
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line:  # Skip empty lines
                # Fix common OCR/extraction issues
                line = line.replace('\x00', '')  # Remove null characters
                line = ' '.join(line.split())  # Normalize whitespace
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _extract_section_info(self, text: str) -> Dict[str, str]:
        """Extract section and heading information from text"""
        section_info = {"section": "", "heading": "", "chapter": ""}
        
        lines = text.split('\n')[:10]  # Check first 10 lines
        
        for line in lines:
            line = line.strip()
            
            # Look for section numbers (e.g., "6.7.12", "5.2.1")
            import re
            section_match = re.search(r'\b(\d+\.\d+(?:\.\d+)?)\b', line)
            if section_match:
                section_info["section"] = section_match.group(1)
            
            # Look for chapter indicators
            if re.search(r'\bCHAPTER\s+\d+\b', line, re.IGNORECASE):
                section_info["chapter"] = line
            
            # Extract potential headings (capitalized lines)
            if line.isupper() and len(line) > 10 and len(line) < 100:
                section_info["heading"] = line
        
        return section_info

class DocumentChunker:
    """Chunk documents for better retrieval"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chunk documents into smaller pieces for better retrieval
        
        Args:
            documents: List of documents to chunk
            
        Returns:
            List of chunked documents
        """
        chunked_docs = []
        
        for doc in documents:
            # Split the document
            chunks = self.text_splitter.split_text(doc.page_content)
            
            for i, chunk in enumerate(chunks):
                # Create new document for each chunk
                chunk_doc = Document(
                    page_content=chunk,
                    metadata={
                        **doc.metadata,
                        "chunk_id": i,
                        "total_chunks": len(chunks)
                    }
                )
                chunked_docs.append(chunk_doc)
        
        return chunked_docs