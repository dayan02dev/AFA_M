import logging
from typing import Dict, Any
from datetime import datetime
import os

class ReportService:
    """Service for generating formatted medical reports"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    async def generate_report(self, diagnosis_data: Dict[str, Any], classification_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate formatted medical report
        
        Args:
            diagnosis_data: Dictionary containing diagnosis and treatment
            classification_data: Dictionary containing classification results
            
        Returns:
            Dictionary containing formatted report
        """
        try:
            # Generate HTML report
            report_html = self._generate_html_report(diagnosis_data, classification_data)
            
            # Generate text version
            report_text = self._generate_text_report(diagnosis_data, classification_data)
            
            # Generate metadata
            meta = {
                'generated_at': datetime.utcnow().isoformat(),
                'diagnosis': diagnosis_data.get('diagnosis_line', ''),
                'classification': classification_data.get('ag_code', ''),
                'g_category': classification_data.get('g_category', '')
            }
            
            return {
                'report_html': report_html,
                'report_text': report_text,
                'meta': meta
            }
            
        except Exception as e:
            self.logger.error(f"Report generation error: {str(e)}")
            raise
    
    def _generate_html_report(self, diagnosis_data: Dict[str, Any], classification_data: Dict[str, Any]) -> str:
        """Generate HTML formatted report"""
        
        # Get data with defaults
        diagnosis_line = diagnosis_data.get('diagnosis_line', 'Medical evaluation completed')
        treatment_advice = diagnosis_data.get('treatment_advice', 'Medical management as appropriate.')
        aux_conditions = diagnosis_data.get('aux_conditions', [])
        
        g_category = classification_data.get('g_category', 'G2')
        ag_code = classification_data.get('ag_code', 'A2G2')
        modifiers = classification_data.get('modifiers', '')
        recommendations = classification_data.get('recommendations', [])
        
        # Build restrictions table
        restrictions_html = self._build_restrictions_table(recommendations)
        
        # Build recommendations list
        recommendations_html = ""
        if recommendations:
            recommendations_html = "<ul>"
            for rec in recommendations:
                recommendations_html += f"<li>{rec}</li>"
            recommendations_html += "</ul>"
        
        # Additional conditions
        aux_conditions_html = ""
        if aux_conditions:
            aux_conditions_html = "<p><strong>Additional Conditions:</strong> " + ", ".join(aux_conditions) + "</p>"
        
        html_template = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Medical Report</title>
            <style>
                body {{
                    font-family: 'Times New Roman', Times, serif;
                    line-height: 1.6;
                    max-width: 800px;
                    margin: 0 auto;
                    padding: 20px;
                    color: #000;
                }}
                .header {{
                    text-align: center;
                    margin-bottom: 30px;
                    border-bottom: 2px solid #000;
                    padding-bottom: 15px;
                }}
                .section {{
                    margin: 20px 0;
                }}
                .section-title {{
                    font-weight: bold;
                    text-decoration: underline;
                    margin-bottom: 10px;
                    font-size: 14px;
                }}
                .diagnosis {{
                    font-weight: bold;
                    font-size: 16px;
                    margin: 15px 0;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin: 15px 0;
                }}
                th, td {{
                    border: 1px solid #000;
                    padding: 8px;
                    text-align: left;
                }}
                th {{
                    background-color: #f5f5f5;
                    font-weight: bold;
                }}
                .classification {{
                    background-color: #f9f9f9;
                    padding: 15px;
                    border: 1px solid #ddd;
                    margin: 15px 0;
                }}
                @media print {{
                    @page {{ size: A4; margin: 18mm; }}
                    body {{ font-size: 12px; }}
                    .no-print {{ display: none; }}
                }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>SUMMARY & OPINION OF GRADED SPECIALIST MEDICINE</h1>
                <p>Medical Case Assessment Report</p>
            </div>
            
            <div class="section">
                <div class="section-title">PART-I PATIENT'S PARTICULARS</div>
                <p><em>Patient details as per case sheet</em></p>
            </div>
            
            <div class="section">
                <div class="section-title">PART-II CLINICAL ASSESSMENT</div>
                <p>Clinical evaluation completed as per medical examination.</p>
            </div>
            
            <div class="diagnosis">
                <strong>Diagnosis:</strong> {diagnosis_line}
            </div>
            
            <div class="section">
                <div class="section-title">PART-III TREATMENT UNDERTAKEN/ADVISED</div>
                <p>{treatment_advice}</p>
                {aux_conditions_html}
            </div>
            
            <div class="section">
                <div class="section-title">PART-IV RECOMMENDATIONS</div>
                
                <div class="classification">
                    <p><strong>1. Medical Classification recommended:</strong> {ag_code}{"(" + modifiers + ")" if modifiers else ""} and G-Category: {g_category}</p>
                </div>
                
                <div class="section-title">2. Medical recommendations & employability restrictions:</div>
                {restrictions_html}
                
                <div class="section-title">3. Other advice (with justification):</div>
                {recommendations_html}
            </div>
            
            <div class="section" style="margin-top: 40px;">
                <p><strong>Date:</strong> {datetime.now().strftime('%d/%m/%Y')}</p>
                <p><strong>Medical Officer</strong></p>
                <p><em>Graded Specialist (Medicine)</em></p>
            </div>
        </body>
        </html>
        """
        
        return html_template
    
    def _build_restrictions_table(self, recommendations: list) -> str:
        """Build the restrictions table based on recommendations"""
        
        # Default all as FIT
        restrictions = {
            'PT': 'FIT',
            'Parade': 'FIT', 
            'Sports': 'FIT',
            'Security Duty': 'FIT',
            'Range Firing': 'FIT',
            'Any other restriction': ''
        }
        
        # Analyze recommendations for restrictions
        rec_text = ' '.join(recommendations).lower()
        
        if 'exempt' in rec_text and ('pt' in rec_text or 'physical' in rec_text):
            restrictions['PT'] = 'Restricted/Exempted'
            restrictions['Any other restriction'] = 'Exempt from strenuous PT'
            
        if 'guard duty' in rec_text:
            restrictions['Security Duty'] = 'Restricted'
            if not restrictions['Any other restriction']:
                restrictions['Any other restriction'] = 'Restricted guard duties'
        
        if 'diabetic diet' in rec_text or 'diet' in rec_text:
            if restrictions['Any other restriction']:
                restrictions['Any other restriction'] += '; Diabetic diet as advised'
            else:
                restrictions['Any other restriction'] = 'Diabetic diet as advised'
        
        # Build table HTML
        table_html = """
        <table>
            <thead>
                <tr>
                    <th>S. No.</th>
                    <th>Type of general military duties</th>
                    <th>Fitness (Fit/Restricted/Exempted)</th>
                </tr>
            </thead>
            <tbody>
        """
        
        for i, (duty, fitness) in enumerate(restrictions.items(), 1):
            table_html += f"""
                <tr>
                    <td>({chr(96 + i)})</td>
                    <td>{duty}</td>
                    <td>{fitness}</td>
                </tr>
            """
        
        table_html += """
            </tbody>
        </table>
        """
        
        return table_html
    
    def _generate_text_report(self, diagnosis_data: Dict[str, Any], classification_data: Dict[str, Any]) -> str:
        """Generate text version of the report"""
        
        diagnosis_line = diagnosis_data.get('diagnosis_line', 'Medical evaluation completed')
        treatment_advice = diagnosis_data.get('treatment_advice', 'Medical management as appropriate.')
        aux_conditions = diagnosis_data.get('aux_conditions', [])
        
        g_category = classification_data.get('g_category', 'G2')
        ag_code = classification_data.get('ag_code', 'A2G2')
        modifiers = classification_data.get('modifiers', '')
        recommendations = classification_data.get('recommendations', [])
        
        text_report = f"""MEDICAL CASE REPORT
{'='*50}

DIAGNOSIS: {diagnosis_line}

PART III - TREATMENT/ADVICE:
{treatment_advice}
"""
        
        if aux_conditions:
            text_report += f"\nAdditional Conditions: {', '.join(aux_conditions)}"
        
        text_report += f"""

PART IV - RECOMMENDATIONS:

1. Medical Classification: {ag_code}{"(" + modifiers + ")" if modifiers else ""} and G-Category: {g_category}

2. Medical recommendations:
"""
        
        for i, rec in enumerate(recommendations, 1):
            text_report += f"   {i}. {rec}\n"
        
        text_report += f"\nReport generated on: {datetime.now().strftime('%d/%m/%Y %H:%M')}"
        
        return text_report