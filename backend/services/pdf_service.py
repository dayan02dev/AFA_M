import logging
import tempfile
import os
from weasyprint import HTML, CSS
from pathlib import Path

class PDFService:
    """Service for PDF generation from HTML"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    async def html_to_pdf(self, html_content: str) -> bytes:
        """
        Convert HTML content to PDF
        
        Args:
            html_content: HTML string to convert
            
        Returns:
            PDF content as bytes
        """
        try:
            # Create a temporary file for the HTML
            with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as tmp_html:
                tmp_html.write(html_content)
                tmp_html_path = tmp_html.name
            
            # Convert to PDF using WeasyPrint
            html_doc = HTML(filename=tmp_html_path)
            
            # Custom CSS for better PDF output
            pdf_css = CSS(string='''
                @page {
                    size: A4;
                    margin: 18mm;
                }
                body {
                    font-family: "Times New Roman", serif;
                    font-size: 12px;
                    line-height: 1.4;
                    color: black;
                }
                .header {
                    page-break-inside: avoid;
                }
                .section {
                    page-break-inside: avoid;
                }
                table {
                    page-break-inside: avoid;
                }
                .classification {
                    background-color: #f9f9f9 !important;
                    -webkit-print-color-adjust: exact;
                    color-adjust: exact;
                }
            ''')
            
            # Generate PDF
            pdf_bytes = html_doc.write_pdf(stylesheets=[pdf_css])
            
            # Cleanup
            os.unlink(tmp_html_path)
            
            return pdf_bytes
            
        except Exception as e:
            self.logger.error(f"PDF generation error: {str(e)}")
            # Cleanup in case of error
            try:
                if 'tmp_html_path' in locals():
                    os.unlink(tmp_html_path)
            except:
                pass
            raise