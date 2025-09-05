import os
import logging
from typing import Dict, List, Any
import pytesseract
from PIL import Image
import fitz  # PyMuPDF
from pdf2image import convert_from_path
import tempfile
from pathlib import Path

class OCRService:
    """Service for Optical Character Recognition processing"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        # Configure Tesseract (adjust path if needed)
        # pytesseract.pytesseract.tesseract_cmd = r'/usr/bin/tesseract'
        
    async def process_file(self, file_path: str) -> Dict[str, Any]:
        """
        Process uploaded file for OCR
        
        Args:
            file_path: Path to the uploaded file
            
        Returns:
            Dictionary containing OCR results
        """
        try:
            file_extension = Path(file_path).suffix.lower()
            
            if file_extension == '.pdf':
                return await self._process_pdf(file_path)
            elif file_extension in ['.jpg', '.jpeg', '.png', '.tiff', '.bmp']:
                return await self._process_image(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")
                
        except Exception as e:
            self.logger.error(f"OCR processing error: {str(e)}")
            raise
    
    async def _process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Process PDF file with OCR"""
        try:
            # First try direct text extraction
            doc = fitz.open(pdf_path)
            pages = []
            total_text = ""
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                page_text = page.get_text()
                
                # If direct text extraction yields little content, use OCR
                if len(page_text.strip()) < 100:  # Threshold for OCR
                    # Convert PDF page to image for OCR
                    with tempfile.TemporaryDirectory() as temp_dir:
                        images = convert_from_path(pdf_path, first_page=page_num+1, last_page=page_num+1, dpi=300)
                        if images:
                            image_path = os.path.join(temp_dir, f"page_{page_num}.png")
                            images[0].save(image_path, 'PNG')
                            page_text = await self._extract_text_from_image(image_path)
                
                pages.append({
                    "page": page_num + 1,
                    "text": page_text.strip()
                })
                total_text += page_text + "\n"
            
            doc.close()
            
            warnings = []
            if len(total_text.strip()) < 50:
                warnings.append("Very little text extracted - image quality may be poor")
            
            return {
                "raw_text": total_text.strip(),
                "pages": pages,
                "source_type": "pdf",
                "warnings": warnings
            }
            
        except Exception as e:
            self.logger.error(f"PDF processing error: {str(e)}")
            raise
    
    async def _process_image(self, image_path: str) -> Dict[str, Any]:
        """Process image file with OCR"""
        try:
            extracted_text = await self._extract_text_from_image(image_path)
            
            warnings = []
            if len(extracted_text.strip()) < 50:
                warnings.append("Very little text extracted - image quality may be poor")
            
            return {
                "raw_text": extracted_text.strip(),
                "pages": [{"page": 1, "text": extracted_text.strip()}],
                "source_type": "image", 
                "warnings": warnings
            }
            
        except Exception as e:
            self.logger.error(f"Image processing error: {str(e)}")
            raise
    
    async def _extract_text_from_image(self, image_path: str) -> str:
        """Extract text from image using Tesseract OCR"""
        try:
            # Open and preprocess image
            image = Image.open(image_path)
            
            # Convert to grayscale if needed
            if image.mode != 'L':
                image = image.convert('L')
            
            # Configure Tesseract for better accuracy
            custom_config = r'--oem 1 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,;:!?()-/% '
            
            # Extract text
            text = pytesseract.image_to_string(image, config=custom_config)
            
            # Clean up text
            text = self._clean_ocr_text(text)
            
            return text
            
        except Exception as e:
            self.logger.error(f"Tesseract OCR error: {str(e)}")
            raise
    
    def _clean_ocr_text(self, text: str) -> str:
        """Clean and normalize OCR extracted text"""
        if not text:
            return ""
        
        # Basic cleaning
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line:  # Skip empty lines
                # Fix common OCR errors
                line = line.replace('|', 'I')  # Common OCR mistake
                line = line.replace('0', 'O').replace('O', '0') # Context-dependent
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)