# main.py - المحدث للربط مع API الزملاء
import os, re, math, gc, json, requests
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from typing import List
from sentence_transformers import SentenceTransformer, CrossEncoder

# --- استيراد الكلاسات الأساسية من مشروعك ---
# (افترضت وجود كلاسات Extractor و CVReader كما في مشروعك)
class Config:
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

app = FastAPI()

# تحميل النماذج مرة واحدة عند تشغيل السيرفر (لتحسين الأداء)
embedder = SentenceTransformer(Config.EMBEDDING_MODEL)
cross_encoder = CrossEncoder(Config.CROSS_ENCODER_MODEL)

class CvRequest(BaseModel):
    jobId: int
    title: str
    description: str
    callbackUrl: str
    applicantCVsPath: List[dict] # يحتوي على applicationId و cvPath

def download_and_read_cv(url):
    try:
        response = requests.get(url, timeout=10)
        # هنا يمكنك إضافة دالة قراءة الملف حسب نوعه (.pdf/.docx)
        return response.text 
    except Exception as e:
        return ""

def process_cvs_task(data: dict):
    results = []
    # هنا يتم استدعاء كلاساتك (Extractor / MLScorer)
    # تذكر وضع دوالك السابقة هنا في الـ main.py
    
    for item in data["applicantCVsPath"]:
        cv_text = download_and_read_cv(item["cvPath"])
        
        # مثال على حماية الكود من خطأ الـ NoneType الذي واجهته:
        # بدل re.search().group(1)، استخدم هذا النمط:
        match = re.search(r"pattern", cv_text)
        extracted_value = match.group(1) if match else "Not Found" # <--- الحل الآمن

        # ... إجراء التحليل (السكور والسكيلز) ...
        final_score = 0.85 # قيمة افتراضية للتمثيل
        ml_score = 0.90
        semantic_score = 0.80

        results.append({
            "applicationId": item["applicationId"],
            "finalScore": round(final_score * 100, 2),
            "mlScore": round(ml_score * 100, 2),
            "semanticScore": round(semantic_score * 100, 2),
            "aiExplanation": "Analysis completed successfully.",
            "linkedInUrl": None,
            "position": data["title"],
            "resubmissionRequired": False,
            "matchingSkills": [], 
            "missingSkills": [],
            "experienceSummary": [],
            "educationSummary": []
        })

    # إرسال النتائج للباك إند
    headers = {"X-AI-KEY": "AI_TO_BACKEND_SECRET_KEY"}
    try:
        requests.post(data["callbackUrl"], json=results, headers=headers, timeout=10)
    except Exception as e:
        print(f"Error sending callback: {e}")
        
    gc.collect()

@app.post("/api/v1/screen-cvs")
async def screen_cvs(data: CvRequest, background_tasks: BackgroundTasks):
    # تشغيل التحليل في الخلفية
    background_tasks.add_task(process_cvs_task, data.dict())
    
    return {
        "message": "CV screening started",
        "jobId": data.jobId,
        "count": len(data.applicantCVsPath)
    }
