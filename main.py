# -*- coding: utf-8 -*-
"""
Full FastAPI Integration - AI CV Screening System
Ready for GitHub and Render deployment.
"""

import os
import re
import math
import gc
import json
import requests
import tempfile
import logging
import warnings
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from typing import List
import docx
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# =========================================================
# 1. CONFIGURATION & AI MODELS SETUP
# =========================================================
class Config:
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    WEIGHTS = {
        "semantic": 0.35,
        "cross_encoder": 0.40,
        "skill": 0.15,
        "experience": 0.10
    }

    SKILL_ALIASES = {
        "python": ["python", "py"], "javascript": ["javascript", "js"], "react": ["react", "reactjs"],
        "machine learning": ["machine learning", "ml"], "sql": ["sql"], "docker": ["docker"],
        "api": ["api", "rest api"], "java": ["java"], "csharp": ["c#", ".net", "asp.net"],
        "nodejs": ["nodejs", "node.js"], "mongodb": ["mongodb"], "aws": ["aws"], "git": ["git"],
        "cybersecurity": ["cybersecurity", "cyber security"], "devops": ["devops"],
        "kubernetes": ["kubernetes", "k8s"], "linux": ["linux"], "html": ["html"], "css": ["css"],
        "angular": ["angular", "angularjs"], "vue.js": ["vue.js", "vue", "vuejs"], "php": ["php"],
        "ruby": ["ruby"], "go": ["golang", "go language"], "swift": ["swift"], "flutter": ["flutter"],
        # يمكنك إضافة بقية المهارات هنا للحفاظ على حجم الملف...
    }

    SKILL_ALIAS_KEY_TO_ID = {
        "python": 177, "javascript": 178, "react": 186, "java": 176, "csharp": 175, "html": 180, "css": 181,
        "nodejs": 227, "mongodb": 280, "sql": 271, "git": 301, "docker": 317, "kubernetes": 318, "aws": 335,
        "linux": 323, "networking": 48, "cybersecurity": 31, "devops": 30, "api": 25, "machine learning": 375,
        "angular": 187, "vue.js": 188, "php": 197, "ruby": 198, "go": 199, "swift": 202, "flutter": 378
    }

# تحميل النماذج عند بدء تشغيل السيرفر
app = FastAPI()
logger.info("Loading AI Models...")
embedder = SentenceTransformer(Config.EMBEDDING_MODEL)
cross_encoder = CrossEncoder(Config.CROSS_ENCODER_MODEL)
logger.info("Models Loaded Successfully!")

# =========================================================
# 2. HELPER FUNCTIONS & EXTRACTORS
# =========================================================
def parse_date_safely(text_context):
    months_map = {
        "jan": "01", "feb": "02", "mar": "03", "apr": "04", "may": "05", "jun": "06",
        "jul": "07", "aug": "08", "sep": "09", "oct": "10", "nov": "11", "dec": "12"
    }
    numeric_range = re.findall(r"\b(0[1-9]|1[0-2])[-/](20\d{2}|19\d{2})\b", text_context)
    if numeric_range:
        return f"{numeric_range[0][1]}-{numeric_range[0][0]}-01"
        
    for month_name, month_num in months_map.items():
        if re.search(rf"\b{month_name}\b", text_context, re.IGNORECASE):
            year_match = re.search(r"\b(20\d{2}|19\d{2})\b", text_context)
            if year_match:
                return f"{year_match.group(1)}-{month_num}-01"
                
    year_only = re.search(r"\b(20\d{2}|19\d{2})\b", text_context)
    if year_only:
        return f"{year_only.group(1)}-01-01"
    return None

def clean_extracted_name(name, strip_words):
    if not name: return "Not Found"
    name = re.sub(r"[:\-,\.\(\)\t]", " ", name)
    for word in strip_words:
        name = re.sub(rf"\b{word}\b", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\s+", " ", name).strip()
    return name if len(name) > 2 else "Not Found"

class CVReader:
    @staticmethod
    def read_file(path):
        text = ""
        try:
            if path.lower().endswith(".pdf"):
                reader = PdfReader(path)
                text = "\n".join([page.extract_text() or "" for page in reader.pages])
            elif path.lower().endswith(".docx"):
                doc = docx.Document(path)
                text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            elif path.lower().endswith(".txt"):
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
        except Exception as e:
            logger.error(f"Error reading {path}: {e}")

        text = str(text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n", text)
        return text.strip()

class Extractor:
    def __init__(self):
        self.skill_patterns = {
            skill: [re.compile(rf"(?<![a-zA-Z0-9]){re.escape(alias)}(?![a-zA-Z0-9])", re.IGNORECASE) for alias in aliases]
            for skill, aliases in Config.SKILL_ALIASES.items()
        }

    def extract_skills(self, text):
        found_skill_ids = set()
        for skill, patterns in self.skill_patterns.items():
            if any(pattern.search(text) for pattern in patterns):
                skill_id = Config.SKILL_ALIAS_KEY_TO_ID.get(skill.lower())
                if skill_id is not None:
                    found_skill_ids.add(skill_id)
        return sorted(list(found_skill_ids))

    def extract_years(self, text):
        lower_text = text.lower()
        years_found = []
        patterns = [
            r"(\d{1,2})\+?\s*(?:years|yrs)\s+(?:of\s+)?experience",
            r"experience\s*(?:of|in)?\s*(\d{1,2})\+?\s*(?:years|yrs)?"
        ]
        for pattern in patterns:
            for x in re.findall(pattern, lower_text):
                value = int(x)
                if 0 <= value <= 40:
                    years_found.append(value)
        return max(years_found) if years_found else 0

def extract_education_info(text):
    education_list = []
    seen_universities = set()
    
    degree_levels = [
        {"level": "PhD", "patterns": [r"\b(ph\.?d\.?|doctorate|doctor of philosophy)\b"]},
        {"level": "Master", "patterns": [r"\b(master(?:'s)?(?:\s+degree)?)\b"]},
        {"level": "Bachelor", "patterns": [r"\b(bachelor(?:'s)?(?:\s+degree)?)\b"]}
    ]
    university_patterns = [
        r"\b(University\s+of\s+[A-Z][A-Za-z&.\s]{2,40})\b",
        r"\b([A-Z][A-Za-z&.\s]{2,40}\sUniversity)\b",
        r"\b([A-Z][A-Za-z&.\s]{2,40}\sCollege)\b"
    ]
    gpa_patterns = [
        r"\b(?:gpa|cgpa|grade|g\.p\.a)\s*[:\-]?\s*([0-4]\.\d{1,3}|4\.0|[5-9]\d(?:\.\d{1,2})?%?)\b",
        r"\b([0-3]\.\d{1,2}|4\.0)\s*/\s*4\b"
    ]

    lines = text.split('\n')
    for i, line in enumerate(lines):
        if any(k in line.lower() for k in ["education", "university", "bachelor", "master", "bsc", "degree", "college"]):
            inst_name, deg_name, gpa_val, from_d, to_d = None, None, None, None, None
            context = line + " " + (lines[i+1] if i+1 < len(lines) else "")
            
            for pat in university_patterns:
                m = re.search(pat, context)
                if m:
                    inst_name = m.group(1).strip() # آمن لأننا داخل if m
                    break
            
            if inst_name:
                inst_name = clean_extracted_name(inst_name, ["From", "To", "Date", "GPA"])
                if inst_name.lower() in seen_universities or inst_name == "Not Found": continue

            for group in degree_levels:
                for pat in group["patterns"]:
                    m = re.search(pat, context, re.IGNORECASE)
                    if m: deg_name = group["level"]; break
                if deg_name: break
                
            for pat in gpa_patterns:
                m = re.search(pat, context, re.IGNORECASE)
                if m: gpa_val = m.group(1).strip(); break
            
            years = re.findall(r"\b(20\d{2}|19\d{2})\b", context)
            if len(years) >= 2:
                from_d, to_d = f"{years[0]}-01-01", f"{years[1]}-01-01"
            elif len(years) == 1:
                to_d = f"{years[0]}-01-01"

            if inst_name and inst_name != "Not Found":
                seen_universities.add(inst_name.lower())
                education_list.append({
                    "institutionName": inst_name, "fromDate": from_d, "toDate": to_d,
                    "degree": deg_name if deg_name else "Bachelor", "gpa": gpa_val if gpa_val else None
                })
    return education_list

def extract_experience_info(text, extractor_instance):
    experience_list = []
    seen_companies = set()
    company_patterns = [
        r"\b([A-Z][A-Za-z0-9\s&.,]{2,30}\s(?:Ltd|Inc|Corp|Company|Solutions|Bank|Center|Institute|Group|Technologies|Software))\b",
        r"(?:Company|Employer)\s*[:\-]\s*([A-Za-z0-9\s&.,]{2,30})"
    ]
    
    blocks = text.split('\n')
    for i, line in enumerate(blocks):
        if any(keyword in line.lower() for keyword in ["engineer", "developer", "analyst", "manager", "intern"]):
            comp_name, from_d, to_d = "Not Found", None, None
            job_title = line.strip()[:60]
            context_text = line + " " + (blocks[i+1] if i+1 < len(blocks) else "")
            
            for pat in company_patterns:
                m = re.search(pat, context_text, re.IGNORECASE)
                if m:
                    comp_name = m.group(1).strip() # آمن
                    break
            
            if comp_name != "Not Found":
                comp_name = clean_extracted_name(comp_name, ["Experience", "Responsibilities", "Using", "Present"])
                if comp_name.lower() in seen_companies or comp_name == "Not Found": continue

            date_range = re.search(r"\b(20\d{2}|19\d{2})\s*[-–—]\s*(20\d{2}|19\d{2}|present|current|now)\b", context_text, re.IGNORECASE)
            if date_range:
                from_d = f"{date_range.group(1)}-01-01"
                to_d = "2026-01-01" if any(w in date_range.group(2).lower() for w in ["present", "current", "now"]) else f"{date_range.group(2)}-01-01"
            else:
                from_d = parse_date_safely(context_text)

            job_skills = extractor_instance.extract_skills(context_text)

            if comp_name != "Not Found":
                seen_companies.add(comp_name.lower())
                experience_list.append({
                    "companyName": comp_name, "fromDate": from_d, "toDate": to_d,
                    "jobTitle": job_title, "description": context_text.strip()[:150] + "...",
                    "skills": job_skills
                })
    return experience_list[:5]

# =========================================================
# 3. FASTAPI ENDPOINTS & LOGIC
# =========================================================
class CvRequest(BaseModel):
    jobId: int
    title: str
    description: str
    callbackUrl: str
    applicantCVsPath: List[dict] # يحتوي على applicationId و cvPath

def download_and_read_cv(url):
    """تقوم بتحميل الـ CV من الرابط إلى ملف مؤقت لتتمكن CVReader من قراءته"""
    try:
        response = requests.get(url, timeout=15)
        if response.status_code == 200:
            ext = ".pdf" if ".pdf" in url.lower() else ".docx" if ".docx" in url.lower() else ".txt"
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_file:
                tmp_file.write(response.content)
                tmp_path = tmp_file.name
            
            text = CVReader.read_file(tmp_path)
            os.remove(tmp_path) # حذف الملف المؤقت فوراً
            return text
    except Exception as e:
        logger.error(f"Error downloading CV from {url}: {e}")
    return ""

def evaluate_cv(cv_text, cv_skills, cv_years, job_desc):
    cv_emb = embedder.encode([cv_text])
    job_emb = embedder.encode([job_desc])
    semantic_score = max(0.0, float(cosine_similarity(cv_emb, job_emb)[0][0]))
    
    cross_logit = cross_encoder.predict([(cv_text, job_desc)])[0]
    cross_score = 1 / (1 + math.exp(-float(cross_logit))) # Sigmoid
    
    job_skills_list = set(Extractor().extract_skills(job_desc))
    cv_skills_set = set(cv_skills)
    
    matched_skill_ids = sorted(list(cv_skills_set & job_skills_list))
    missing_skill_ids = sorted(list(job_skills_list - cv_skills_set))
    
    skill_score = len(matched_skill_ids) / len(job_skills_list) if job_skills_list else 0.0
    exp_score = min(cv_years / 10.0, 1.0)
    
    final_score = (
        semantic_score * Config.WEIGHTS["semantic"] +
        cross_score * Config.WEIGHTS["cross_encoder"] +
        skill_score * Config.WEIGHTS["skill"] +
        exp_score * Config.WEIGHTS["experience"]
    )
    return final_score, cross_score, semantic_score, matched_skill_ids, missing_skill_ids

def process_cvs_task(data: dict):
    results = []
    extractor = Extractor()
    
    for item in data["applicantCVsPath"]:
        cv_text = download_and_read_cv(item["cvPath"])
        if not cv_text:
            continue
            
        text_lower = cv_text.lower()
        skills = extractor.extract_skills(cv_text)
        years = extractor.extract_years(cv_text)
        
        education_summary = extract_education_info(cv_text)
        experience_summary = extract_experience_info(cv_text, extractor)
        
        # استخراج LinkedIn بطريقة آمنة من NoneType
        linkedin_match = re.search(r"(https?:\/\/)?(www\.)?linkedin\.com\/in\/[A-Za-z0-9_-]+", cv_text, re.IGNORECASE)
        linkedin_url = linkedin_match.group(0) if linkedin_match else None
        
        final_score, ml_score, semantic_score, matched_skills, missing_skills = evaluate_cv(
            text_lower, skills, years, data["description"].lower()
        )
        
        resubmission = bool(final_score < 0.45)
        ai_explanation = f"Candidate matches {len(matched_skills)} specific skills. Semantic match is {semantic_score*100:.1f}%. Experience level: {years} years."

        results.append({
            "applicationId": item["applicationId"],
            "finalScore": round(final_score * 100, 2),
            "mlScore": round(ml_score * 100, 2),
            "semanticScore": round(semantic_score * 100, 2),
            "aiExplanation": ai_explanation,
            "linkedInUrl": linkedin_url,
            "position": data["title"],
            "resubmissionRequired": resubmission,
            "matchingSkills": [int(x) for x in matched_skills], 
            "missingSkills": [int(x) for x in missing_skills],
            "experienceSummary": experience_summary,
            "educationSummary": education_summary
        })

    # إرسال النتائج
    headers = {"X-AI-KEY": "AI_TO_BACKEND_SECRET_KEY"}
    try:
        requests.post(data["callbackUrl"], json=results, headers=headers, timeout=20)
    except Exception as e:
        logger.error(f"Error sending callback: {e}")
        
    gc.collect()

@app.post("/api/v1/screen-cvs")
async def screen_cvs(data: CvRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(process_cvs_task, data.dict())
    return {
        "message": "CV screening started",
        "jobId": data.jobId,
        "count": len(data.applicantCVsPath)
    }
