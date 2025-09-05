import os
import logging
from typing import Dict, Any
from dotenv import load_dotenv
from emergentintegrations.llm.chat import LlmChat, UserMessage
import json

load_dotenv()

class DiagnosisService:
    """Service for generating medical diagnosis and treatment advice using LLM"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Initialize LLM client
        self.api_key = os.environ.get('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        
        self.model = os.environ.get('GEN_MODEL', 'gpt-5-mini')
        
        # Initialize chat client
        self.chat = LlmChat(
            api_key=self.api_key,
            session_id="diagnosis_session", 
            system_message=self._get_system_prompt()
        ).with_model("openai", self.model)
        
    def _get_system_prompt(self) -> str:
        """Get system prompt for medical diagnosis"""
        return """You are an experienced Indian Air Force medical officer writing concise, clinically sound medical case assessments.

Instructions:
- Use only the provided structured medical metrics
- Output EXACTLY in JSON format with these fields:
  (1) "diagnosis_line": a single-line primary diagnosis
  (2) "treatment_advice": 3-5 sentences with medication + lifestyle guidance
  (3) "aux_conditions": array of additional conditions if present
  (4) "rationale": brief explanation of diagnosis reasoning

- Use formal clinical tone suitable for Indian Air Force medical case sheets
- If values are borderline, state "probable" only if strongly indicated
- Focus on the most significant findings
- Include specific medication dosages when appropriate
- Always mention follow-up requirements

Example output format:
{
  "diagnosis_line": "Type II Diabetes Mellitus (newly detected)",
  "treatment_advice": "37-year-old airman with markedly elevated blood glucose and HbA1c consistent with Type II diabetes. Advised strict diabetic diet (<1800 kcal/day) and regular exercise. Started on Metformin SR 500 mg twice daily. No diabetic retinopathy noted; quarterly follow-up recommended.",
  "aux_conditions": ["Overweight (BMI 28.3)", "Borderline hypertension"],
  "rationale": "HbA1c 8.9% and fasting glucose 143 mg/dL clearly indicate diabetes. No complications present."
}"""

    async def generate_diagnosis(self, parsed_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate diagnosis and treatment advice from parsed medical data
        
        Args:
            parsed_data: Dictionary containing parsed medical metrics
            
        Returns:
            Dictionary containing diagnosis and treatment advice
        """
        try:
            # Format the medical data for the prompt
            formatted_data = self._format_medical_data(parsed_data)
            
            # Create prompt
            prompt = f"""Based on the following patient data, provide a medical diagnosis and treatment plan:

{formatted_data}

Return your response in the exact JSON format specified in the instructions."""
            
            # Send to LLM
            user_message = UserMessage(text=prompt)
            response = await self.chat.send_message(user_message)
            
            # Parse JSON response
            try:
                result = json.loads(response)
                
                # Validate required fields
                required_fields = ['diagnosis_line', 'treatment_advice', 'aux_conditions', 'rationale']
                for field in required_fields:
                    if field not in result:
                        result[field] = [] if field == 'aux_conditions' else ""
                
                return result
                
            except json.JSONDecodeError:
                # Fallback parsing if JSON is malformed
                self.logger.warning("LLM response was not valid JSON, attempting manual parsing")
                return self._fallback_parse_response(response, parsed_data)
            
        except Exception as e:
            self.logger.error(f"Diagnosis generation error: {str(e)}")
            # Return a fallback diagnosis based on parsed data
            return self._generate_fallback_diagnosis(parsed_data)
    
    def _format_medical_data(self, data: Dict[str, Any]) -> str:
        """Format medical data for LLM prompt"""
        formatted = []
        
        # Demographics
        demographics = data.get('demographics', {})
        if demographics:
            formatted.append("PATIENT DEMOGRAPHICS:")
            for key, value in demographics.items():
                formatted.append(f"  {key.replace('_', ' ').title()}: {value}")
        
        # Vitals
        vitals = data.get('vitals', {})
        if vitals:
            formatted.append("\nVITAL SIGNS:")
            for key, value in vitals.items():
                unit = self._get_unit(key)
                formatted.append(f"  {key.replace('_', ' ').title()}: {value}{unit}")
        
        # Labs
        labs = data.get('labs', {})
        if labs:
            formatted.append("\nLABORATORY RESULTS:")
            for key, value in labs.items():
                if key == 'diff' and isinstance(value, dict):
                    formatted.append("  Differential Count:")
                    for diff_key, diff_value in value.items():
                        formatted.append(f"    {diff_key.title()}: {diff_value}%")
                else:
                    unit = self._get_unit(key)
                    formatted.append(f"  {key.replace('_', ' ').title()}: {value}{unit}")
        
        # Findings
        findings = data.get('findings', {})
        if findings:
            formatted.append("\nCLINICAL FINDINGS:")
            for key, value in findings.items():
                formatted.append(f"  {key.replace('_', ' ').title()}: {value}")
        
        # Flags
        flags = data.get('flags', [])
        if flags:
            formatted.append(f"\nDATA FLAGS: {', '.join(flags)}")
        
        return '\n'.join(formatted)
    
    def _get_unit(self, field: str) -> str:
        """Get appropriate unit for medical field"""
        unit_map = {
            'height_cm': ' cm',
            'weight_kg': ' kg',
            'bmi': '',
            'bp_sys': ' mmHg',
            'bp_dia': ' mmHg', 
            'pulse': ' /min',
            'sugar_f': ' mg/dL',
            'sugar_pp': ' mg/dL',
            'hba1c': '%',
            'creatinine': ' mg/dL',
            'uric_acid': ' mg/dL',
            'chol_total': ' mg/dL',
            'triglyceride': ' mg/dL',
            'hdl': ' mg/dL',
            'ldl': ' mg/dL',
            'sgot': ' U/L',
            'sgpt': ' U/L',
            'bilirubin_total': ' mg/dL',
            'urea': ' mg/dL',
            'hb': ' g/dL',
            'tlc': ' /cumm'
        }
        return unit_map.get(field, '')
    
    def _fallback_parse_response(self, response: str, parsed_data: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback parsing when JSON response is malformed"""
        try:
            # Try to extract key components from free text
            lines = response.split('\n')
            
            diagnosis_line = ""
            treatment_advice = ""
            aux_conditions = []
            rationale = ""
            
            current_section = None
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                if 'diagnosis' in line.lower() and ':' in line:
                    diagnosis_line = line.split(':', 1)[1].strip().strip('"')
                elif 'treatment' in line.lower() and ':' in line:
                    treatment_advice = line.split(':', 1)[1].strip().strip('"')
                elif 'rationale' in line.lower() and ':' in line:
                    rationale = line.split(':', 1)[1].strip().strip('"')
            
            # If still empty, generate basic diagnosis
            if not diagnosis_line:
                diagnosis_line = self._infer_diagnosis(parsed_data)
            
            if not treatment_advice:
                treatment_advice = self._generate_basic_treatment(parsed_data)
            
            return {
                'diagnosis_line': diagnosis_line,
                'treatment_advice': treatment_advice,
                'aux_conditions': aux_conditions,
                'rationale': rationale
            }
            
        except Exception as e:
            self.logger.error(f"Fallback parsing error: {str(e)}")
            return self._generate_fallback_diagnosis(parsed_data)
    
    def _generate_fallback_diagnosis(self, parsed_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate basic diagnosis when LLM fails"""
        labs = parsed_data.get('labs', {})
        vitals = parsed_data.get('vitals', {})
        flags = parsed_data.get('flags', [])
        
        diagnosis_line = "Medical evaluation completed"
        treatment_advice = "Patient evaluation completed. Results reviewed and appropriate management initiated."
        aux_conditions = []
        
        # Basic rule-based diagnosis
        if labs.get('hba1c', 0) > 6.5 or labs.get('sugar_f', 0) > 126:
            diagnosis_line = "Type II Diabetes Mellitus"
            treatment_advice = "Elevated blood glucose and HbA1c consistent with diabetes. Dietary modifications and medication therapy initiated. Regular monitoring required."
            
        elif vitals.get('bp_sys', 0) > 140 or vitals.get('bp_dia', 0) > 90:
            diagnosis_line = "Hypertension"
            treatment_advice = "Elevated blood pressure noted. Lifestyle modifications and antihypertensive therapy as appropriate. Regular BP monitoring advised."
        
        # Add auxiliary conditions based on flags
        if 'hypertension_indicated' in flags:
            aux_conditions.append("Hypertension")
        
        if vitals.get('bmi', 0) > 25:
            aux_conditions.append(f"Overweight (BMI {vitals.get('bmi')})")
        
        return {
            'diagnosis_line': diagnosis_line,
            'treatment_advice': treatment_advice,
            'aux_conditions': aux_conditions,
            'rationale': "Generated from rule-based analysis of medical parameters"
        }
    
    def _infer_diagnosis(self, parsed_data: Dict[str, Any]) -> str:
        """Infer basic diagnosis from data"""
        labs = parsed_data.get('labs', {})
        vitals = parsed_data.get('vitals', {})
        
        if labs.get('hba1c', 0) > 6.5 or labs.get('sugar_f', 0) > 126:
            return "Type II Diabetes Mellitus"
        elif vitals.get('bp_sys', 0) > 140:
            return "Hypertension"
        else:
            return "Routine medical evaluation"
    
    def _generate_basic_treatment(self, parsed_data: Dict[str, Any]) -> str:
        """Generate basic treatment advice"""
        age = parsed_data.get('demographics', {}).get('age', 'Adult')
        
        return f"{age}-year-old patient evaluated. Medical management initiated as appropriate. Regular follow-up advised."