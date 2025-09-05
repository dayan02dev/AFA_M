from fastapi import FastAPI, APIRouter, File, UploadFile, HTTPException
from fastapi.responses import Response
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime
import tempfile
import json

# Import our services
from services.ocr_service import OCRService
from services.parse_service import ParseService
from services.diagnosis_service import DiagnosisService
from services.rag_service import RAGService
from services.report_service import ReportService
from services.pdf_service import PDFService

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app
app = FastAPI(title="Medical Report Processing API", version="1.0.0")
api_router = APIRouter(prefix="/api")

# Initialize services
ocr_service = OCRService()
parse_service = ParseService()
diagnosis_service = DiagnosisService()
rag_service = RAGService()
report_service = ReportService()
pdf_service = PDFService()

# Pydantic Models
class OCRResponse(BaseModel):
    raw_text: str
    pages: List[Dict[str, Any]]
    source_type: str
    warnings: List[str] = []

class ParseRequest(BaseModel):
    raw_text: str

class ParsedMetrics(BaseModel):
    demographics: Optional[Dict[str, Any]] = {}
    vitals: Optional[Dict[str, Any]] = {}
    labs: Optional[Dict[str, Any]] = {}
    findings: Optional[Dict[str, Any]] = {}
    flags: List[str] = []

class DiagnosisResponse(BaseModel):
    diagnosis_line: str
    treatment_advice: str
    aux_conditions: List[str] = []
    rationale: Optional[str] = ""

class ClassificationRequest(BaseModel):
    diagnosis_line: str
    treatment_context: str
    role: str = "ground_duty"
    key_metrics: Dict[str, Any] = {}

class ClassificationResponse(BaseModel):
    g_category: str
    ag_code: str
    modifiers: str = ""
    recommendations: List[str] = []
    citations: List[Dict[str, Any]] = []

class ReportResponse(BaseModel):
    report_html: str
    report_text: str
    meta: Dict[str, Any]

# Health check
@api_router.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.utcnow()}

# OCR Endpoint
@api_router.post("/v1/ocr", response_model=OCRResponse)
async def process_ocr(file: UploadFile = File(...)):
    """Process uploaded medical report for OCR"""
    try:
        # Validate file type
        if not file.content_type.startswith(('image/', 'application/pdf')):
            raise HTTPException(status_code=400, detail="Only images and PDFs are supported")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
        
        # Process with OCR service
        result = await ocr_service.process_file(tmp_file_path)
        
        # Cleanup
        os.unlink(tmp_file_path)
        
        return OCRResponse(**result)
    
    except Exception as e:
        logging.error(f"OCR processing error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")

# Parse Endpoint
@api_router.post("/v1/parse", response_model=ParsedMetrics)
async def parse_metrics(request: ParseRequest):
    """Parse medical metrics from OCR text"""
    try:
        result = await parse_service.parse_text(request.raw_text)
        return ParsedMetrics(**result)
    except Exception as e:
        logging.error(f"Parsing error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Parsing failed: {str(e)}")

# Diagnosis Endpoint  
@api_router.post("/v1/diagnose", response_model=DiagnosisResponse)
async def generate_diagnosis(metrics: ParsedMetrics):
    """Generate diagnosis and treatment advice"""
    try:
        result = await diagnosis_service.generate_diagnosis(metrics.dict())
        return DiagnosisResponse(**result)
    except Exception as e:
        logging.error(f"Diagnosis error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Diagnosis generation failed: {str(e)}")

# Classification Endpoint
@api_router.post("/v1/classify", response_model=ClassificationResponse) 
async def classify_medical(request: ClassificationRequest):
    """Classify medical case using RAG over IAP guidelines"""
    try:
        result = await rag_service.classify_case(request.dict())
        return ClassificationResponse(**result)
    except Exception as e:
        logging.error(f"Classification error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")

# Report Generation Endpoint
@api_router.post("/v1/report", response_model=ReportResponse)
async def generate_report(diagnosis: DiagnosisResponse, classification: ClassificationResponse):
    """Generate formatted medical report"""
    try:
        result = await report_service.generate_report(diagnosis.dict(), classification.dict())
        return ReportResponse(**result) 
    except Exception as e:
        logging.error(f"Report generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")

# PDF Generation Endpoint
@api_router.post("/v1/report/pdf")
async def generate_pdf(report_html: str):
    """Generate PDF from report HTML"""
    try:
        pdf_bytes = await pdf_service.html_to_pdf(report_html)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=medical_report.pdf"}
        )
    except Exception as e:
        logging.error(f"PDF generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {str(e)}")

# Pipeline Endpoint (convenience)
@api_router.post("/v1/pipeline")
async def full_pipeline(file: UploadFile = File(...)):
    """Complete pipeline from upload to report"""
    try:
        # Step 1: OCR
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
        
        ocr_result = await ocr_service.process_file(tmp_file_path)
        os.unlink(tmp_file_path)
        
        # Step 2: Parse
        parse_result = await parse_service.parse_text(ocr_result["raw_text"])
        
        # Step 3: Diagnose
        diagnosis_result = await diagnosis_service.generate_diagnosis(parse_result)
        
        # Step 4: Classify
        classification_request = {
            "diagnosis_line": diagnosis_result["diagnosis_line"],
            "treatment_context": diagnosis_result["treatment_advice"],
            "role": "ground_duty",
            "key_metrics": {**parse_result.get("vitals", {}), **parse_result.get("labs", {})}
        }
        classification_result = await rag_service.classify_case(classification_request)
        
        # Step 5: Generate Report
        report_result = await report_service.generate_report(diagnosis_result, classification_result)
        
        return {
            "ocr": ocr_result,
            "parsed_metrics": parse_result,
            "diagnosis": diagnosis_result,
            "classification": classification_result,
            "report": report_result
        }
        
    except Exception as e:
        logging.error(f"Pipeline error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {str(e)}")

# Include router
app.include_router(api_router)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()