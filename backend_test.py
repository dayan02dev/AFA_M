#!/usr/bin/env python3

import requests
import sys
import json
import time
from datetime import datetime
from pathlib import Path
import tempfile
import os

class MedicalReportAPITester:
    def __init__(self, base_url="http://localhost:8001/api"):
        self.base_url = base_url
        self.tests_run = 0
        self.tests_passed = 0
        self.test_results = []

    def log_test(self, name, success, details=""):
        """Log test result"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1
            print(f"✅ {name} - PASSED")
        else:
            print(f"❌ {name} - FAILED: {details}")
        
        self.test_results.append({
            "name": name,
            "success": success,
            "details": details
        })

    def test_health_check(self):
        """Test health check endpoint"""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=10)
            success = response.status_code == 200
            details = f"Status: {response.status_code}"
            if success:
                data = response.json()
                details += f", Response: {data}"
            self.log_test("Health Check", success, details)
            return success
        except Exception as e:
            self.log_test("Health Check", False, str(e))
            return False

    def create_test_image(self):
        """Create a simple test image file for testing"""
        try:
            from PIL import Image, ImageDraw, ImageFont
            
            # Create a simple image with medical text
            width, height = 800, 600
            image = Image.new('RGB', (width, height), color='white')
            draw = ImageDraw.Draw(image)
            
            # Try to use a default font, fallback to basic if not available
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
            except:
                font = ImageFont.load_default()
            
            # Medical text content
            text_lines = [
                "MEDICAL CASE SHEET",
                "",
                "Patient Name: John Doe",
                "Age: 45 years",
                "Gender: Male",
                "",
                "VITALS:",
                "Height: 175 cm",
                "Weight: 80 kg", 
                "Blood Pressure: 140/90 mmHg",
                "Pulse: 85 bpm",
                "",
                "LAB RESULTS:",
                "Fasting Glucose: 180 mg/dL",
                "HbA1c: 8.5%",
                "Total Cholesterol: 220 mg/dL",
                "",
                "CLINICAL FINDINGS:",
                "Patient presents with polyuria,",
                "polydipsia, and fatigue.",
                "No previous history of diabetes."
            ]
            
            # Draw text on image
            y_position = 30
            for line in text_lines:
                draw.text((30, y_position), line, fill='black', font=font)
                y_position += 25
            
            # Save as temporary PNG file
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                image.save(f.name, 'PNG')
                return f.name
                
        except Exception as e:
            print(f"Failed to create test image: {e}")
            # Fallback: try to find any existing image file in the system
            try:
                # Create a minimal 1x1 pixel image as last resort
                from PIL import Image
                img = Image.new('RGB', (1, 1), color='white')
                with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                    img.save(f.name, 'PNG')
                    return f.name
            except:
                return None

    def test_ocr_endpoint(self, test_file_path):
        """Test OCR endpoint"""
        try:
            with open(test_file_path, 'rb') as f:
                files = {'file': ('test_medical.png', f, 'image/png')}
                response = requests.post(f"{self.base_url}/v1/ocr", files=files, timeout=30)
            
            success = response.status_code == 200
            details = f"Status: {response.status_code}"
            
            if success:
                data = response.json()
                details += f", Raw text length: {len(data.get('raw_text', ''))}"
            else:
                details += f", Error: {response.text}"
                
            self.log_test("OCR Endpoint", success, details)
            return response.json() if success else None
        except Exception as e:
            self.log_test("OCR Endpoint", False, str(e))
            return None

    def test_parse_endpoint(self, raw_text):
        """Test parse endpoint"""
        try:
            payload = {"raw_text": raw_text}
            response = requests.post(f"{self.base_url}/v1/parse", json=payload, timeout=30)
            
            success = response.status_code == 200
            details = f"Status: {response.status_code}"
            
            if success:
                data = response.json()
                details += f", Demographics: {bool(data.get('demographics'))}, Vitals: {bool(data.get('vitals'))}, Labs: {bool(data.get('labs'))}"
            else:
                details += f", Error: {response.text}"
                
            self.log_test("Parse Endpoint", success, details)
            return response.json() if success else None
        except Exception as e:
            self.log_test("Parse Endpoint", False, str(e))
            return None

    def test_diagnosis_endpoint(self, parsed_metrics):
        """Test diagnosis endpoint"""
        try:
            response = requests.post(f"{self.base_url}/v1/diagnose", json=parsed_metrics, timeout=60)
            
            success = response.status_code == 200
            details = f"Status: {response.status_code}"
            
            if success:
                data = response.json()
                details += f", Diagnosis: {data.get('diagnosis_line', 'N/A')[:50]}..."
            else:
                details += f", Error: {response.text}"
                
            self.log_test("Diagnosis Endpoint", success, details)
            return response.json() if success else None
        except Exception as e:
            self.log_test("Diagnosis Endpoint", False, str(e))
            return None

    def test_classification_endpoint(self, diagnosis_data, parsed_metrics):
        """Test classification endpoint"""
        try:
            payload = {
                "diagnosis_line": diagnosis_data.get("diagnosis_line", ""),
                "treatment_context": diagnosis_data.get("treatment_advice", ""),
                "role": "ground_duty",
                "key_metrics": {
                    **parsed_metrics.get("vitals", {}),
                    **parsed_metrics.get("labs", {})
                }
            }
            response = requests.post(f"{self.base_url}/v1/classify", json=payload, timeout=30)
            
            success = response.status_code == 200
            details = f"Status: {response.status_code}"
            
            if success:
                data = response.json()
                details += f", G-Category: {data.get('g_category')}, AG-Code: {data.get('ag_code')}"
                
                # Check for RAG-specific features
                citations = data.get('citations', [])
                if citations:
                    details += f", Citations: {len(citations)} found"
                    for citation in citations[:2]:  # Show first 2 citations
                        if citation.get('section'):
                            details += f" [Sec {citation['section']}]"
                else:
                    details += ", No citations (may be using basic classification)"
                    
            else:
                details += f", Error: {response.text}"
                
            self.log_test("Classification Endpoint", success, details)
            return response.json() if success else None
        except Exception as e:
            self.log_test("Classification Endpoint", False, str(e))
            return None

    def test_report_endpoint(self, diagnosis_data, classification_data):
        """Test report generation endpoint"""
        try:
            response = requests.post(f"{self.base_url}/v1/report", 
                                   json={"diagnosis": diagnosis_data, "classification": classification_data}, 
                                   timeout=30)
            
            success = response.status_code == 200
            details = f"Status: {response.status_code}"
            
            if success:
                data = response.json()
                details += f", Report HTML length: {len(data.get('report_html', ''))}"
            else:
                details += f", Error: {response.text}"
                
            self.log_test("Report Generation Endpoint", success, details)
            return response.json() if success else None
        except Exception as e:
            self.log_test("Report Generation Endpoint", False, str(e))
            return None

    def test_pdf_endpoint(self, report_html):
        """Test PDF generation endpoint"""
        try:
            # Send report_html as query parameter
            params = {"report_html": report_html}
            response = requests.post(f"{self.base_url}/v1/report/pdf", params=params, timeout=30)
            
            success = response.status_code == 200
            details = f"Status: {response.status_code}"
            
            if success:
                details += f", PDF size: {len(response.content)} bytes"
            else:
                details += f", Error: {response.text}"
                
            self.log_test("PDF Generation Endpoint", success, details)
            return success
        except Exception as e:
            self.log_test("PDF Generation Endpoint", False, str(e))
            return False

    def test_full_pipeline(self, test_file_path):
        """Test the complete pipeline endpoint"""
        try:
            with open(test_file_path, 'rb') as f:
                files = {'file': ('test_medical.png', f, 'image/png')}
                response = requests.post(f"{self.base_url}/v1/pipeline", files=files, timeout=120)
            
            success = response.status_code == 200
            details = f"Status: {response.status_code}"
            
            if success:
                data = response.json()
                has_ocr = bool(data.get('ocr'))
                has_parsed = bool(data.get('parsed_metrics'))
                has_diagnosis = bool(data.get('diagnosis'))
                has_classification = bool(data.get('classification'))
                has_report = bool(data.get('report'))
                
                details += f", OCR: {has_ocr}, Parsed: {has_parsed}, Diagnosis: {has_diagnosis}, Classification: {has_classification}, Report: {has_report}"
            else:
                details += f", Error: {response.text}"
                
            self.log_test("Full Pipeline Endpoint", success, details)
            return response.json() if success else None
        except Exception as e:
            self.log_test("Full Pipeline Endpoint", False, str(e))
            return None

    def test_diabetes_rag_classification(self):
        """Test RAG classification specifically for diabetes cases"""
        try:
            # Create a diabetes-specific test case
            diabetes_diagnosis = {
                "diagnosis_line": "Type II Diabetes Mellitus (newly detected)",
                "treatment_advice": "37-year-old airman with markedly elevated blood glucose and HbA1c consistent with Type II diabetes. Advised strict diabetic diet and regular exercise. Started on Metformin SR 500 mg twice daily. Quarterly follow-up recommended.",
                "aux_conditions": ["Overweight (BMI 28.3)"],
                "rationale": "HbA1c 8.5% and fasting glucose 180 mg/dL clearly indicate diabetes."
            }
            
            diabetes_metrics = {
                "demographics": {"age": 37, "gender": "Male"},
                "vitals": {"height_cm": 175, "weight_kg": 80, "bmi": 26.1, "bp_sys": 130, "bp_dia": 85},
                "labs": {"sugar_f": 180, "hba1c": 8.5, "chol_total": 220}
            }
            
            payload = {
                "diagnosis_line": diabetes_diagnosis["diagnosis_line"],
                "treatment_context": diabetes_diagnosis["treatment_advice"],
                "role": "ground_duty",
                "key_metrics": {**diabetes_metrics["vitals"], **diabetes_metrics["labs"]}
            }
            
            response = requests.post(f"{self.base_url}/v1/classify", json=payload, timeout=60)
            
            success = response.status_code == 200
            details = f"Status: {response.status_code}"
            
            if success:
                data = response.json()
                g_category = data.get('g_category')
                ag_code = data.get('ag_code')
                modifiers = data.get('modifiers', '')
                citations = data.get('citations', [])
                recommendations = data.get('recommendations', [])
                
                details += f", G-Category: {g_category}, AG-Code: {ag_code}"
                if modifiers:
                    details += f", Modifiers: {modifiers}"
                
                # Check for expected diabetes classification
                expected_diabetes_classification = (
                    g_category == "G4" and 
                    ag_code == "A4G4" and 
                    "T-12" in modifiers
                )
                
                if expected_diabetes_classification:
                    details += " [EXPECTED DIABETES CLASSIFICATION ✓]"
                else:
                    details += f" [UNEXPECTED: Expected A4G4(T-12) for newly diagnosed diabetes]"
                
                # Check RAG citations
                if citations:
                    details += f", Citations: {len(citations)}"
                    for citation in citations:
                        if citation.get('section') == '6.7.12':
                            details += " [IAP 6.7.12 FOUND ✓]"
                            break
                    else:
                        details += " [Expected Section 6.7.12 not found]"
                else:
                    details += " [NO CITATIONS - RAG may not be working]"
                
                # Check recommendations
                if recommendations:
                    diabetes_keywords = ['diabetes', 'diabetic', 'glucose', 'HbA1c', 'quarterly']
                    relevant_recs = [rec for rec in recommendations if any(keyword.lower() in rec.lower() for keyword in diabetes_keywords)]
                    if relevant_recs:
                        details += f" [DIABETES-SPECIFIC RECOMMENDATIONS ✓]"
                    else:
                        details += f" [Generic recommendations only]"
                
            else:
                details += f", Error: {response.text}"
                
            self.log_test("Diabetes RAG Classification", success, details)
            return response.json() if success else None
            
        except Exception as e:
            self.log_test("Diabetes RAG Classification", False, str(e))
            return None
    def run_all_tests(self):
        """Run all backend API tests"""
        print("🔍 Starting Medical Report API Testing...")
        print(f"🌐 Testing against: {self.base_url}")
        print("=" * 60)
        
        # Test 1: Health Check
        if not self.test_health_check():
            print("❌ Health check failed - stopping tests")
            return False
        
        # Create test file
        test_file = self.create_test_image()
        if not test_file:
            print("❌ Failed to create test file - stopping tests")
            return False
        
        try:
            # Test 2: Individual endpoints
            print("\n📋 Testing Individual Endpoints:")
            
            # OCR
            ocr_result = self.test_ocr_endpoint(test_file)
            if not ocr_result:
                print("❌ OCR failed - skipping dependent tests")
                return False
            
            # Parse
            parse_result = self.test_parse_endpoint(ocr_result.get('raw_text', ''))
            if not parse_result:
                print("❌ Parse failed - skipping dependent tests")
                return False
            
            # Diagnosis (this uses LLM - may take longer)
            print("🧠 Testing LLM Integration (may take 30-60 seconds)...")
            diagnosis_result = self.test_diagnosis_endpoint(parse_result)
            if not diagnosis_result:
                print("❌ Diagnosis failed - skipping dependent tests")
                return False
            
            # Classification
            classification_result = self.test_classification_endpoint(diagnosis_result, parse_result)
            if not classification_result:
                print("❌ Classification failed - skipping dependent tests")
                return False
            
            # Report Generation
            report_result = self.test_report_endpoint(diagnosis_result, classification_result)
            if not report_result:
                print("❌ Report generation failed - skipping PDF test")
            else:
                # PDF Generation
                self.test_pdf_endpoint(report_result.get('report_html', ''))
            
            # Test 3: RAG-specific diabetes test
            print("\n🧬 Testing RAG-Enhanced Classification:")
            self.test_diabetes_rag_classification()
            
            # Test 4: Full Pipeline
            print("\n🔄 Testing Full Pipeline:")
            pipeline_result = self.test_full_pipeline(test_file)
            
        finally:
            # Cleanup
            if os.path.exists(test_file):
                os.unlink(test_file)
        
        # Print summary
        print("\n" + "=" * 60)
        print(f"📊 Test Summary: {self.tests_passed}/{self.tests_run} tests passed")
        
        if self.tests_passed == self.tests_run:
            print("🎉 All tests passed!")
            return True
        else:
            print("❌ Some tests failed. Check details above.")
            print("\nFailed Tests:")
            for result in self.test_results:
                if not result["success"]:
                    print(f"  - {result['name']}: {result['details']}")
            return False

def main():
    tester = MedicalReportAPITester()
    success = tester.run_all_tests()
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())