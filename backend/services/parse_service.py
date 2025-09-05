import re
import logging
from typing import Dict, List, Any, Optional
import json

class ParseService:
    """Service for parsing medical data from OCR text"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Common medical field patterns
        self.patterns = {
            # Demographics
            'age': [r'age[:\s]*(\d+)', r'(\d+)\s*y(?:ear)?s?\s*old', r'(\d+)\s*yrs?'],
            'sex': [r'sex[:\s]*([mf])', r'gender[:\s]*([mf])', r'([mf])ale'],
            
            # Vitals
            'height_cm': [r'h(?:ei)?ght[:\s]*(\d+)\s*cm', r'ht[:\s]*(\d+)\s*cm'],
            'weight_kg': [r'w(?:ei)?ght[:\s]*(\d+)\s*kg', r'wt[:\s]*(\d+)\s*kg', r'(\d+)\s*kgs?'],
            'bmi': [r'bmi[:\s]*(\d+\.?\d*)', r'body\s*mass\s*index[:\s]*(\d+\.?\d*)'],
            'bp_sys': [r'bp[:\s]*(\d+)/\d+', r'blood\s*pressure[:\s]*(\d+)/\d+', r'(\d+)/\d+\s*mmhg'],
            'bp_dia': [r'bp[:\s]*\d+/(\d+)', r'blood\s*pressure[:\s]*\d+/(\d+)', r'\d+/(\d+)\s*mmhg'],
            'pulse': [r'pulse[:\s]*(\d+)', r'hr[:\s]*(\d+)', r'heart\s*rate[:\s]*(\d+)'],
            
            # Lab values
            'sugar_f': [r'sugar\s*(?:\(?f\)?)[:\s]*(\d+)', r'fasting\s*glucose[:\s]*(\d+)', r'fbg[:\s]*(\d+)'],
            'sugar_pp': [r'sugar\s*(?:\(?pp\)?)[:\s]*(\d+)', r'post\s*prandial[:\s]*(\d+)', r'ppbg[:\s]*(\d+)'],
            'hba1c': [r'hba1c[:\s]*(\d+\.?\d*)', r'hb\s*a1c[:\s]*(\d+\.?\d*)', r'glyc(?:o)?sylated[:\s]*(\d+\.?\d*)'],
            'creatinine': [r'creatinine[:\s]*(\d+\.?\d*)', r'creat[:\s]*(\d+\.?\d*)'],
            'uric_acid': [r'uric\s*acid[:\s]*(\d+\.?\d*)', r'urea[:\s]*(\d+\.?\d*)'],
            'chol_total': [r'cholesterol[:\s]*(\d+)', r'total\s*chol[:\s]*(\d+)', r'tc[:\s]*(\d+)'],
            'triglyceride': [r'triglyceride[:\s]*(\d+)', r'tg[:\s]*(\d+)', r'tgl[:\s]*(\d+)'],
            'hdl': [r'hdl[:\s]*(\d+)', r'hdl\s*chol[:\s]*(\d+)'],
            'ldl': [r'ldl[:\s]*(\d+)', r'ldl\s*chol[:\s]*(\d+)'],
            'sgot': [r'sgot[:\s]*(\d+)', r'ast[:\s]*(\d+)'],
            'sgpt': [r'sgpt[:\s]*(\d+)', r'alt[:\s]*(\d+)'],
            'bilirubin_total': [r'bilirubin[:\s]*(\d+\.?\d*)', r'total\s*bil[:\s]*(\d+\.?\d*)'],
            'urea': [r'urea[:\s]*(\d+)', r'bun[:\s]*(\d+)'],
            'hb': [r'hb[:\s]*(\d+\.?\d*)', r'hemoglobin[:\s]*(\d+\.?\d*)'],
            'tlc': [r'tlc[:\s]*(\d+\.?\d*)', r'total\s*leukocyte[:\s]*(\d+\.?\d*)', r'wbc[:\s]*(\d+\.?\d*)'],
        }
        
        # Differential count patterns
        self.diff_patterns = {
            'lymphocyte': [r'lymph(?:ocyte)?[:\s]*(\d+)', r'l[:\s]*(\d+)%'],
            'monocyte': [r'mono(?:cyte)?[:\s]*(\d+)', r'm[:\s]*(\d+)%'],
            'eosinophil': [r'eos(?:inophil)?[:\s]*(\d+)', r'e[:\s]*(\d+)%'],
            'neutrophil': [r'neut(?:rophil)?[:\s]*(\d+)', r'n[:\s]*(\d+)%'],
            'basophil': [r'baso(?:phil)?[:\s]*(\d+)', r'b[:\s]*(\d+)%'],
        }
        
    async def parse_text(self, raw_text: str) -> Dict[str, Any]:
        """
        Parse medical metrics from OCR text
        
        Args:
            raw_text: Raw text from OCR
            
        Returns:
            Dictionary containing parsed medical data
        """
        try:
            # Normalize text for better pattern matching
            normalized_text = self._normalize_text(raw_text)
            
            # Extract demographics
            demographics = self._extract_demographics(normalized_text)
            
            # Extract vitals
            vitals = self._extract_vitals(normalized_text)
            
            # Extract lab values
            labs = self._extract_labs(normalized_text)
            
            # Extract findings
            findings = self._extract_findings(normalized_text)
            
            # Calculate derived values
            if vitals.get('height_cm') and vitals.get('weight_kg'):
                height_m = vitals['height_cm'] / 100
                vitals['bmi'] = round(vitals['weight_kg'] / (height_m ** 2), 1)
            
            # Generate flags
            flags = self._generate_flags(demographics, vitals, labs)
            
            return {
                'demographics': demographics,
                'vitals': vitals,
                'labs': labs,
                'findings': findings,
                'flags': flags
            }
            
        except Exception as e:
            self.logger.error(f"Parsing error: {str(e)}")
            raise
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for better pattern matching"""
        # Convert to lowercase for consistent matching
        text = text.lower()
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Fix common OCR issues
        text = text.replace(':', ' : ')
        text = text.replace('/', ' / ')
        
        return text
    
    def _extract_demographics(self, text: str) -> Dict[str, Any]:
        """Extract demographic information"""
        demographics = {}
        
        for field, patterns in self.patterns.items():
            if field in ['age', 'sex']:
                value = self._extract_first_match(text, patterns)
                if value:
                    if field == 'age':
                        demographics[field] = int(value)
                    elif field == 'sex':
                        demographics[field] = value.upper()
        
        return demographics
    
    def _extract_vitals(self, text: str) -> Dict[str, Any]:
        """Extract vital signs"""
        vitals = {}
        
        vital_fields = ['height_cm', 'weight_kg', 'bmi', 'bp_sys', 'bp_dia', 'pulse']
        
        for field in vital_fields:
            patterns = self.patterns.get(field, [])
            value = self._extract_first_match(text, patterns)
            if value:
                try:
                    if field in ['height_cm', 'weight_kg', 'bp_sys', 'bp_dia', 'pulse']:
                        vitals[field] = int(float(value))
                    else:
                        vitals[field] = float(value)
                except ValueError:
                    continue
        
        return vitals
    
    def _extract_labs(self, text: str) -> Dict[str, Any]:
        """Extract laboratory values"""
        labs = {}
        
        lab_fields = [
            'sugar_f', 'sugar_pp', 'hba1c', 'creatinine', 'uric_acid',
            'chol_total', 'triglyceride', 'hdl', 'ldl', 'sgot', 'sgpt',
            'bilirubin_total', 'urea', 'hb', 'tlc'
        ]
        
        for field in lab_fields:
            patterns = self.patterns.get(field, [])
            value = self._extract_first_match(text, patterns)
            if value:
                try:
                    if field in ['sugar_f', 'sugar_pp', 'chol_total', 'triglyceride', 'hdl', 'ldl', 'sgot', 'sgpt', 'urea']:
                        labs[field] = int(float(value))
                    else:
                        labs[field] = float(value)
                except ValueError:
                    continue
        
        # Extract differential count
        diff = {}
        for field, patterns in self.diff_patterns.items():
            value = self._extract_first_match(text, patterns)
            if value:
                try:
                    diff[field] = int(float(value))
                except ValueError:
                    continue
        
        if diff:
            labs['diff'] = diff
        
        return labs
    
    def _extract_findings(self, text: str) -> Dict[str, Any]:
        """Extract clinical findings"""
        findings = {}
        
        # Look for common findings sections
        finding_keywords = {
            'fundoscopy': ['fundoscopy', 'fundus', 'retina', 'diabetic retinopathy'],
            'usg_abdomen': ['usg', 'ultrasound', 'abdomen', 'fatty liver', 'hepatomegaly'],
            'ecg': ['ecg', 'electrocardiogram', 'ekg'],
            'chest_xray': ['chest', 'x-ray', 'xray', 'cxr']
        }
        
        for finding_type, keywords in finding_keywords.items():
            for keyword in keywords:
                if keyword in text:
                    # Extract surrounding context (simple approach)
                    start = text.find(keyword)
                    end = min(start + 100, len(text))
                    context = text[start:end]
                    
                    # Clean up the context
                    context = context.replace('\n', ' ').strip()
                    if context:
                        findings[finding_type] = context
                        break
        
        return findings
    
    def _extract_first_match(self, text: str, patterns: List[str]) -> Optional[str]:
        """Extract first matching value from text using patterns"""
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None
    
    def _generate_flags(self, demographics: Dict, vitals: Dict, labs: Dict) -> List[str]:
        """Generate flags for data quality and inferences"""
        flags = []
        
        # Check for missing critical values
        critical_fields = ['age', 'height_cm', 'weight_kg', 'bp_sys', 'bp_dia']
        missing_critical = [field for field in critical_fields 
                          if not demographics.get(field) and not vitals.get(field)]
        
        if missing_critical:
            flags.append("missing_critical_values")
        
        # Check for inferred units
        if vitals.get('bmi') and not labs.get('bmi'):
            flags.append("bmi_calculated")
        
        # Check for abnormal values (basic screening)
        if vitals.get('bp_sys', 0) > 140 or vitals.get('bp_dia', 0) > 90:
            flags.append("hypertension_indicated")
        
        if labs.get('sugar_f', 0) > 126 or labs.get('hba1c', 0) > 6.5:
            flags.append("diabetes_indicated")
        
        return flags