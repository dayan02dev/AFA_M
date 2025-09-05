import React, { useState, useCallback } from "react";
import "./App.css";
import axios from "axios";
import { Upload, FileText, Brain, Database, FileCheck, Download, Loader2 } from "lucide-react";
import { Card } from "./components/ui/card";
import { Button } from "./components/ui/button";
import { Badge } from "./components/ui/badge";
import { Alert, AlertDescription } from "./components/ui/alert";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./components/ui/tabs";
import { toast } from "./hooks/use-toast";
import { Toaster } from "./components/ui/toaster";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [processing, setProcessing] = useState(false);
  const [currentStep, setCurrentStep] = useState("");
  const [results, setResults] = useState({
    ocr: null,
    parsed: null,
    diagnosis: null,
    classification: null,
    report: null
  });
  const [error, setError] = useState("");

  const handleFileSelect = useCallback((event) => {
    const file = event.target.files[0];
    if (file) {
      if (file.size > 10 * 1024 * 1024) {
        setError("File size must be less than 10MB");
        return;
      }
      if (!file.type.startsWith('image/') && file.type !== 'application/pdf') {
        setError("Only images and PDF files are supported");
        return;
      }
      setSelectedFile(file);
      setError("");
    }
  }, []);

  const handleDrop = useCallback((event) => {
    event.preventDefault();
    const file = event.dataTransfer.files[0];
    if (file) {
      setSelectedFile(file);
      setError("");
    }
  }, []);

  const handleDragOver = useCallback((event) => {
    event.preventDefault();
  }, []);

  const processReport = async () => {
    if (!selectedFile) return;
    
    setProcessing(true);
    setError("");
    setResults({});
    
    try {
      const formData = new FormData();
      formData.append('file', selectedFile);
      
      setCurrentStep("Processing OCR...");
      const response = await axios.post(`${API}/v1/pipeline`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 120000
      });
      
      setResults(response.data);
      setCurrentStep("");
      toast({
        title: "Success!",
        description: "Medical report processed successfully",
      });
      
    } catch (err) {
      console.error('Processing error:', err);
      setError(err.response?.data?.detail || "Processing failed. Please try again.");
      toast({
        title: "Error",
        description: "Failed to process medical report",
        variant: "destructive",
      });
    } finally {
      setProcessing(false);
    }
  };

  const downloadPDF = async () => {
    if (!results.report?.report_html) return;
    
    try {
      const response = await axios.post(`${API}/v1/report/pdf`, 
        { report_html: results.report.report_html },
        { responseType: 'blob' }
      );
      
      const blob = new Blob([response.data], { type: 'application/pdf' });
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'medical_report.pdf';
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      document.body.removeChild(a);
      
      toast({
        title: "Success!",
        description: "PDF downloaded successfully",
      });
      
    } catch (err) {
      console.error('PDF download error:', err);
      toast({
        title: "Error", 
        description: "Failed to download PDF",
        variant: "destructive",
      });
    }
  };

  const renderMetrics = (metrics) => {
    if (!metrics) return null;
    
    return (
      <div className="space-y-4">
        {metrics.demographics && (
          <div>
            <h4 className="font-semibold text-gray-800 mb-2">Demographics</h4>
            <div className="grid grid-cols-2 gap-2 text-sm">
              {Object.entries(metrics.demographics).map(([key, value]) => (
                <div key={key} className="flex justify-between">
                  <span className="text-gray-600 capitalize">{key.replace('_', ' ')}:</span>
                  <span className="font-medium">{value}</span>
                </div>
              ))}
            </div>
          </div>
        )}
        
        {metrics.vitals && (
          <div>
            <h4 className="font-semibold text-gray-800 mb-2">Vitals</h4>
            <div className="grid grid-cols-2 gap-2 text-sm">
              {Object.entries(metrics.vitals).map(([key, value]) => (
                <div key={key} className="flex justify-between">
                  <span className="text-gray-600 capitalize">{key.replace('_', ' ')}:</span>
                  <span className="font-medium">{value}</span>
                </div>
              ))}
            </div>
          </div>
        )}
        
        {metrics.labs && (
          <div>
            <h4 className="font-semibold text-gray-800 mb-2">Lab Results</h4>
            <div className="grid grid-cols-2 gap-2 text-sm">
              {Object.entries(metrics.labs).map(([key, value]) => (
                <div key={key} className="flex justify-between">
                  <span className="text-gray-600 capitalize">{key.replace('_', ' ')}:</span>
                  <span className="font-medium">{value}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100">
      <div className="container mx-auto px-4 py-8 max-w-6xl">
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold text-gray-900 mb-4">
            Medical Report Processor
          </h1>
          <p className="text-lg text-gray-600 max-w-2xl mx-auto">
            AI-powered medical case sheet analysis with automated diagnosis and classification
          </p>
        </div>

        {/* Upload Section */}
        <Card className="p-8 mb-8 bg-white shadow-lg">
          <div 
            className="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center hover:border-blue-400 transition-colors"
            onDrop={handleDrop}
            onDragOver={handleDragOver}
          >
            <Upload className="mx-auto h-12 w-12 text-gray-400 mb-4" />
            <div className="space-y-2">
              <p className="text-lg font-medium text-gray-900">
                Upload Medical Case Sheet
              </p>
              <p className="text-gray-500">
                Drag and drop or click to select (JPG, PNG, PDF - Max 10MB)
              </p>
              <input
                type="file"
                accept="image/*,.pdf"
                onChange={handleFileSelect}
                className="hidden"
                id="file-upload"
              />
              <div>
                <label htmlFor="file-upload" className="cursor-pointer inline-block">
                  <span className="mt-4 px-4 py-2 bg-blue-500 text-white rounded hover:bg-blue-600 transition-colors inline-block">
                    Choose File
                  </span>
                </label>
              </div>
            </div>
            
            {selectedFile && (
              <div className="mt-4 p-4 bg-blue-50 rounded-lg">
                <p className="text-sm font-medium text-blue-900">
                  Selected: {selectedFile.name}
                </p>
                <p className="text-sm text-blue-600">
                  Size: {(selectedFile.size / 1024 / 1024).toFixed(2)} MB
                </p>
              </div>
            )}
          </div>

          {error && (
            <Alert className="mt-4 border-red-200 bg-red-50">
              <AlertDescription className="text-red-700">{error}</AlertDescription>
            </Alert>
          )}

          <div className="flex justify-center mt-6">
            <button
              onClick={processReport}
              disabled={!selectedFile || processing}
              className={`px-8 py-3 text-lg rounded font-medium transition-colors ${
                !selectedFile || processing 
                  ? 'bg-gray-400 text-gray-700 cursor-not-allowed' 
                  : 'bg-blue-500 text-white hover:bg-blue-600'
              }`}
            >
              {processing ? (
                <>
                  <Loader2 className="mr-2 h-5 w-5 animate-spin inline" />
                  {currentStep || "Processing..."}
                </>
              ) : (
                <>
                  <Brain className="mr-2 h-5 w-5 inline" />
                  Generate Report
                </>
              )}
            </button>
          </div>
        </Card>

        {/* Results Section */}
        {(results.ocr || processing) && (
          <Card className="p-6 bg-white shadow-lg">
            <Tabs defaultValue="extracted" className="w-full">
              <TabsList className="grid w-full grid-cols-5">
                <TabsTrigger value="extracted" className="flex items-center gap-2">
                  <FileText className="h-4 w-4" />
                  Extracted
                </TabsTrigger>
                <TabsTrigger value="diagnosis" className="flex items-center gap-2">
                  <Brain className="h-4 w-4" />
                  Diagnosis
                </TabsTrigger>
                <TabsTrigger value="classification" className="flex items-center gap-2">
                  <Database className="h-4 w-4" />
                  Classification
                </TabsTrigger>
                <TabsTrigger value="report" className="flex items-center gap-2">
                  <FileCheck className="h-4 w-4" />
                  Report
                </TabsTrigger>
                <TabsTrigger value="download" className="flex items-center gap-2">
                  <Download className="h-4 w-4" />
                  Download
                </TabsTrigger>
              </TabsList>

              <TabsContent value="extracted" className="space-y-4">
                <h3 className="text-xl font-semibold">Extracted Medical Data</h3>
                {results.parsed_metrics ? (
                  renderMetrics(results.parsed_metrics)
                ) : (
                  <p className="text-gray-500">Processing extracted data...</p>
                )}
              </TabsContent>

              <TabsContent value="diagnosis" className="space-y-4">
                <h3 className="text-xl font-semibold">AI Diagnosis & Treatment</h3>
                {results.diagnosis ? (
                  <div className="space-y-4">
                    <div>
                      <h4 className="font-semibold text-gray-800 mb-2">Diagnosis</h4>
                      <p className="text-lg font-medium text-blue-900">
                        {results.diagnosis.diagnosis_line}
                      </p>
                    </div>
                    <div>
                      <h4 className="font-semibold text-gray-800 mb-2">Treatment Advice</h4>
                      <p className="text-gray-700 leading-relaxed">
                        {results.diagnosis.treatment_advice}
                      </p>
                    </div>
                    {results.diagnosis.aux_conditions && results.diagnosis.aux_conditions.length > 0 && (
                      <div>
                        <h4 className="font-semibold text-gray-800 mb-2">Additional Conditions</h4>
                        <div className="flex flex-wrap gap-2">
                          {results.diagnosis.aux_conditions.map((condition, index) => (
                            <Badge key={index} variant="secondary">{condition}</Badge>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <p className="text-gray-500">Generating diagnosis...</p>
                )}
              </TabsContent>

              <TabsContent value="classification" className="space-y-4">
                <h3 className="text-xl font-semibold">Medical Classification</h3>
                {results.classification ? (
                  <div className="space-y-4">
                    <div className="grid grid-cols-3 gap-4">
                      <div className="text-center p-4 bg-blue-50 rounded-lg">
                        <h4 className="font-semibold text-gray-800">G-Category</h4>
                        <p className="text-2xl font-bold text-blue-900">
                          {results.classification.g_category}
                        </p>
                      </div>
                      <div className="text-center p-4 bg-green-50 rounded-lg">
                        <h4 className="font-semibold text-gray-800">A/G Code</h4>
                        <p className="text-2xl font-bold text-green-900">
                          {results.classification.ag_code}
                        </p>
                      </div>
                      <div className="text-center p-4 bg-orange-50 rounded-lg">
                        <h4 className="font-semibold text-gray-800">Modifiers</h4>
                        <p className="text-2xl font-bold text-orange-900">
                          {results.classification.modifiers || "None"}
                        </p>
                      </div>
                    </div>
                    
                    {results.classification.recommendations && results.classification.recommendations.length > 0 && (
                      <div>
                        <h4 className="font-semibold text-gray-800 mb-2">Recommendations</h4>
                        <ul className="list-disc list-inside space-y-1 text-gray-700">
                          {results.classification.recommendations.map((rec, index) => (
                            <li key={index}>{rec}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    
                    {results.classification.citations && results.classification.citations.length > 0 && (
                      <div>
                        <h4 className="font-semibold text-gray-800 mb-2">Citations</h4>
                        <div className="space-y-2">
                          {results.classification.citations.map((citation, index) => (
                            <div key={index} className="p-3 bg-gray-50 rounded border-l-4 border-blue-400">
                              <p className="text-sm font-medium">Section {citation.section}, Page {citation.pages?.join(", ")}</p>
                              <p className="text-sm text-gray-600 italic">"{citation.quote}"</p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <p className="text-gray-500">Generating classification...</p>
                )}
              </TabsContent>

              <TabsContent value="report" className="space-y-4">
                <h3 className="text-xl font-semibold">Generated Report</h3>
                {results.report ? (
                  <div className="bg-white border rounded-lg p-6 max-h-96 overflow-y-auto">
                    <div dangerouslySetInnerHTML={{ __html: results.report.report_html }} />
                  </div>
                ) : (
                  <p className="text-gray-500">Generating report...</p>
                )}
              </TabsContent>

              <TabsContent value="download" className="space-y-4">
                <h3 className="text-xl font-semibold">Download Report</h3>
                <div className="text-center py-8">
                  <button
                    onClick={downloadPDF}
                    disabled={!results.report}
                    className={`px-8 py-3 text-lg rounded font-medium transition-colors ${
                      !results.report 
                        ? 'bg-gray-400 text-gray-700 cursor-not-allowed' 
                        : 'bg-green-500 text-white hover:bg-green-600'
                    }`}
                  >
                    <Download className="mr-2 h-5 w-5 inline" />
                    Download PDF Report
                  </button>
                  <p className="text-sm text-gray-500 mt-2">
                    Generate a print-ready PDF version of the medical report
                  </p>
                </div>
              </TabsContent>
            </Tabs>
          </Card>
        )}
      </div>
      <Toaster />
    </div>
  );
}

export default App;