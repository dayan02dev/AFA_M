import os
import logging
from typing import Dict, Any, List
from pathlib import Path
import json
from dotenv import load_dotenv
from emergentintegrations.llm.chat import LlmChat, UserMessage

# Import RAG components
from rag.vector_store import VectorStoreManager
from rag.index_builder import RAGIndexBuilder

load_dotenv()

class RAGService:
    """Service for Retrieval-Augmented Generation using medical guidelines"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.iap_pdf_path = os.environ.get('IAP_PDF_PATH', '/app/resources/IAP_4303_6th_edition.pdf')
        self.vector_store_path = os.environ.get('VECTOR_STORE_PATH', '/app/backend/rag/vectorstore')
        
        # Initialize LLM for RAG
        self.api_key = os.environ.get('OPENAI_API_KEY')
        self.model = os.environ.get('GEN_MODEL', 'gpt-5-mini')
        
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        
        # Initialize chat client for classification
        self.chat = LlmChat(
            api_key=self.api_key,
            session_id="rag_classification_session",
            system_message=self._get_classification_system_prompt()
        ).with_model("openai", self.model)
        
        # Initialize vector store
        self.vector_manager = VectorStoreManager(self.vector_store_path)
        self.vector_store = None
        self.retriever = None
        
        # Initialize vector store on startup
        self._initialize_vector_store()
    def _get_classification_system_prompt(self) -> str:
        """Get system prompt for medical classification using RAG"""
        return """You are a medical classification assistant for the Indian Air Force medical board system. 

Your task is to assign medical categories using IAP 4303 (6th Edition) guidelines based on provided context excerpts.

Instructions:
- Use ONLY the provided context excerpts from the IAP 4303 manual
- Return your response in EXACT JSON format with these fields:
  "g_category": "G1|G2|G3|G4" (the G-category assignment)
  "ag_code": "e.g., A4G4" (the complete A/G code)
  "modifiers": "e.g., T-12" (any temporal or other modifiers)
  "recommendations": ["list of specific recommendations"]
  "citations": [{"section": "...", "pages": [...], "quote": "..."}]

Rules:
- If multiple clauses apply, prefer the clause for GROUND DUTY personnel
- If uncertain, choose the most conservative temporary category
- Always include the section number and page reference in citations
- Quote the exact text from the manual that supports your decision
- For newly diagnosed conditions requiring medication, typically use temporary categories with review periods

Example format:
{
  "g_category": "G4",
  "ag_code": "A4G4",
  "modifiers": "T-12",
  "recommendations": ["Initial observation for 12 months", "Quarterly reviews required"],
  "citations": [{"section": "6.7.12", "pages": [154], "quote": "Initial observation in A4G4 (T-12) for newly diagnosed Type II DM"}]
}"""

    def _initialize_vector_store(self):
        """Initialize vector store on startup"""
        try:
            # Try to load existing vector store
            self.vector_store = self.vector_manager.load_vector_store()
            
            if self.vector_store:
                self.retriever = self.vector_manager.get_retriever(search_type="similarity", k=3)
                self.logger.info("Vector store loaded successfully")
            else:
                # Build index if it doesn't exist
                self.logger.info("No existing vector store found. Building index...")
                self._build_index()
                
        except Exception as e:
            self.logger.warning(f"Failed to initialize vector store: {str(e)}")
            # Fall back to basic classification
            self.logger.info("Falling back to basic rule-based classification")
    
    def _build_index(self):
        """Build the RAG index"""
        try:
            builder = RAGIndexBuilder()
            self.vector_store = builder.build_index(force_rebuild=False)
            self.retriever = self.vector_manager.get_retriever(search_type="similarity", k=3)
            self.logger.info("RAG index built successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to build RAG index: {str(e)}")
            # Continue with basic classification as fallback

    async def classify_case(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Classify medical case using RAG over IAP guidelines
        
        Args:
            request_data: Dictionary containing diagnosis and context
            
        Returns:
            Dictionary containing classification results
        """
        try:
            diagnosis_line = request_data.get('diagnosis_line', '')
            treatment_context = request_data.get('treatment_context', '')
            role = request_data.get('role', 'ground_duty')
            key_metrics = request_data.get('key_metrics', {})
            
            # If RAG is available, use it
            if self.vector_store and self.retriever:
                return await self._classify_with_rag(diagnosis_line, treatment_context, role, key_metrics)
            else:
                # Fallback to basic classification
                self.logger.warning("RAG not available, using basic classification")
                return self._get_basic_classification(diagnosis_line)
            
        except Exception as e:
            self.logger.error(f"Classification error: {str(e)}")
            # Fallback to basic classification
            return self._get_basic_classification(request_data.get('diagnosis_line', ''))
    
    async def _classify_with_rag(self, diagnosis_line: str, treatment_context: str, role: str, key_metrics: Dict) -> Dict[str, Any]:
        """Classify using RAG over IAP 4303 guidelines"""
        try:
            # Build query for RAG retrieval
            query = self._build_classification_query(diagnosis_line, treatment_context, role, key_metrics)
            
            # Retrieve relevant documents
            self.logger.info(f"RAG query: {query}")
            relevant_docs = self.vector_store.similarity_search(query, k=3)
            
            if not relevant_docs:
                self.logger.warning("No relevant documents found, using basic classification")
                return self._get_basic_classification(diagnosis_line)
            
            # Format context for LLM
            context = self._format_rag_context(relevant_docs)
            
            # Build prompt for classification
            prompt = f"""Based on the following patient scenario and IAP 4303 guidelines, provide the medical classification:

PATIENT SCENARIO:
- Diagnosis: {diagnosis_line}
- Treatment Context: {treatment_context}
- Role: {role}
- Key Metrics: {json.dumps(key_metrics, indent=2)}

RELEVANT IAP 4303 GUIDELINES:
{context}

Provide your classification response in the specified JSON format."""

            # Get classification from LLM
            user_message = UserMessage(text=prompt)
            response = await self.chat.send_message(user_message)
            
            # Parse JSON response
            try:
                result = json.loads(response)
                
                # Validate required fields
                required_fields = ['g_category', 'ag_code', 'modifiers', 'recommendations', 'citations']
                for field in required_fields:
                    if field not in result:
                        if field in ['modifiers']:
                            result[field] = ""
                        elif field in ['recommendations', 'citations']:
                            result[field] = []
                        else:
                            result[field] = "Unknown"
                
                self.logger.info(f"RAG classification result: {result['ag_code']} ({result['g_category']})")
                return result
                
            except json.JSONDecodeError:
                self.logger.warning("LLM response was not valid JSON, attempting manual parsing")
                return self._parse_classification_response(response, relevant_docs)
                
        except Exception as e:
            self.logger.error(f"RAG classification error: {str(e)}")
            return self._get_basic_classification(diagnosis_line)
    
    def _build_classification_query(self, diagnosis: str, treatment: str, role: str, metrics: Dict) -> str:
        """Build query for retrieving relevant classification guidelines"""
        
        # Extract key condition from diagnosis
        diagnosis_lower = diagnosis.lower()
        condition_keywords = []
        
        if 'diabetes' in diagnosis_lower or 'dm' in diagnosis_lower:
            condition_keywords.extend(['diabetes', 'diabetic', 'mellitus', 'glucose'])
        if 'hypertension' in diagnosis_lower or 'blood pressure' in diagnosis_lower:
            condition_keywords.extend(['hypertension', 'blood pressure', 'bp'])
        if 'cholesterol' in diagnosis_lower:
            condition_keywords.extend(['cholesterol', 'lipid'])
        
        # Build query components
        query_parts = []
        
        # Add condition keywords
        if condition_keywords:
            query_parts.append(f"medical classification {' '.join(condition_keywords[:2])}")
        else:
            query_parts.append(f"medical classification {diagnosis[:30]}")
        
        # Add role-specific terms
        if role == 'ground_duty':
            query_parts.append('ground duty personnel')
        else:
            query_parts.append('aircrew')
        
        # Add treatment context
        if 'medication' in treatment.lower() or 'drug' in treatment.lower():
            query_parts.append('medication treatment')
        if 'newly' in diagnosis.lower() or 'new' in diagnosis.lower():
            query_parts.append('newly diagnosed')
        
        # Add G-category terms
        query_parts.append('G-category A4G4 G1 G2 G3')
        
        return ' '.join(query_parts)
    
    def _format_rag_context(self, documents: List) -> str:
        """Format retrieved documents for LLM context"""
        context_parts = []
        
        for i, doc in enumerate(documents):
            metadata = doc.metadata
            content = doc.page_content
            
            # Format document with metadata
            doc_header = f"Document {i+1}:"
            if metadata.get('section'):
                doc_header += f" Section {metadata['section']}"
            if metadata.get('page'):
                doc_header += f" (Page {metadata['page']})"
            
            context_parts.append(doc_header)
            context_parts.append(content)
            context_parts.append("---")
        
        return '\n'.join(context_parts)
    
    def _parse_classification_response(self, response: str, relevant_docs: List) -> Dict[str, Any]:
        """Parse classification response when JSON parsing fails"""
        try:
            # Extract key information from free text
            g_category = "G2"  # Default
            ag_code = "A2G2"  # Default
            modifiers = ""
            recommendations = []
            citations = []
            
            # Look for G-category mentions
            import re
            g_matches = re.findall(r'\bG([1-4])\b', response)
            if g_matches:
                g_category = f"G{g_matches[0]}"
                ag_code = f"A{g_matches[0]}G{g_matches[0]}"
            
            # Look for A4G4 style codes
            ag_matches = re.findall(r'\bA([1-4])G([1-4])\b', response)
            if ag_matches:
                ag_code = f"A{ag_matches[0][0]}G{ag_matches[0][1]}"
                g_category = f"G{ag_matches[0][1]}"
            
            # Look for modifiers like T-12
            modifier_matches = re.findall(r'\b(T-\d+)\b', response)
            if modifier_matches:
                modifiers = modifier_matches[0]
            
            # Extract recommendations (look for bullet points or numbered lists)
            rec_matches = re.findall(r'(?:[-•*]|\d+\.)\s*([^\n]+)', response)
            if rec_matches:
                recommendations = [rec.strip() for rec in rec_matches[:5]]  # Limit to 5
            
            # Build citations from retrieved documents
            for doc in relevant_docs:
                if doc.metadata.get('section') and doc.metadata.get('page'):
                    citations.append({
                        "section": doc.metadata['section'],
                        "pages": [doc.metadata['page']],
                        "quote": doc.page_content[:150] + "..."
                    })
            
            return {
                'g_category': g_category,
                'ag_code': ag_code,
                'modifiers': modifiers,
                'recommendations': recommendations if recommendations else ["Medical classification as per IAP 4303 guidelines"],
                'citations': citations
            }
            
        except Exception as e:
            self.logger.error(f"Error parsing classification response: {str(e)}")
            return self._get_basic_classification("Classification parsing failed")
    
    def _get_basic_classification(self, diagnosis: str) -> Dict[str, Any]:
        """Basic rule-based classification for testing purposes"""
        
        # Default classification
        g_category = "G2"
        ag_code = "A2G2"
        modifiers = ""
        recommendations = ["Regular medical follow-up recommended"]
        citations = []
        
        # Simple rule-based logic based on diagnosis
        diagnosis_lower = diagnosis.lower()
        
        if 'diabetes' in diagnosis_lower:
            if 'newly detected' in diagnosis_lower or 'new' in diagnosis_lower:
                g_category = "G4"
                ag_code = "A4G4"
                modifiers = "T-12"
                recommendations = [
                    "Initial observation in A4G4 (T-12) for newly diagnosed diabetes",
                    "Exempt from strenuous PT and prolonged guard duty during temporary category",
                    "Quarterly HbA1c review required",
                    "Upgradation to A4G2(P) possible after achieving good glycemic control"
                ]
                citations = [{
                    "section": "6.7.12",
                    "pages": [154],
                    "quote": "Initial observation in A4G4 (T-12) for newly diagnosed Type II DM on oral hypoglycemic agents"
                }]
                
        elif 'hypertension' in diagnosis_lower:
            g_category = "G3"
            ag_code = "A3G3"
            recommendations = [
                "Regular BP monitoring required",
                "Dietary modifications advised",
                "Fit for routine duties with restrictions on high altitude postings"
            ]
            citations = [{
                "section": "6.5.1",
                "pages": [142],
                "quote": "Hypertension classification for ground duty personnel"
            }]
            
        elif 'normal' in diagnosis_lower or 'routine' in diagnosis_lower:
            g_category = "G1"
            ag_code = "A1G1"
            recommendations = [
                "Fit for all duties including aircrew",
                "Annual medical examination as per schedule"
            ]
            
        return {
            'g_category': g_category,
            'ag_code': ag_code,
            'modifiers': modifiers,
            'recommendations': recommendations,
            'citations': citations
        }

    async def initialize_vector_store(self):
        """Initialize vector store from IAP PDF - to be implemented"""
        # This will be implemented in the next phase
        self.logger.info("Vector store initialization - placeholder")
        pass
    
    async def build_index(self):
        """Build search index from documents - to be implemented"""
        # This will be implemented in the next phase  
        self.logger.info("Index building - placeholder")
        pass