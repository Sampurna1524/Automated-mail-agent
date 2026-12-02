"""Hybrid LLM email personalizer (Gemini -> Groq failover) + dynamic tailored draft generator."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from .models import Company, Contact, DraftEmail, derive_recipient_greeting, validate_email_content

GEMINI_MODELS = ("gemini-2.5-flash", "gemini-2.0-flash")
GROQ_MODEL = "llama-3.3-70b-versatile"


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 30) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_dynamic_fallback_draft(
    *,
    profile: dict[str, Any],
    company: Company,
    contact: Contact,
) -> DraftEmail:
    """Build a domain- and role-tailored draft for newly discovered companies without LLM keys."""
    greeting = derive_recipient_greeting(contact.name)
    focus_lower = f"{company.focus_area} {' '.join(company.target_roles)}".lower()

    if any(k in focus_lower for k in ("vision", "opencv", "yolo", "robot", "medical", "imaging", "mri", "radiology", "drone")):
        highlight = (
            "At Selec Controls Pvt. Ltd., I built an automated OpenCV + YOLOv8 PCB inspection pipeline tested across 1,000 units, "
            "and at Roboserv4i I engineered a real-time YOLO/OpenCV inference pipeline on Raspberry Pi for the DuctBot robot "
            "(Winner, IIT Mandi Hive 3.0 Pitch Challenge). I have also published 3 peer-reviewed AI/medical-imaging papers, including an IEEE Best Paper (98.2% ADNI MRI accuracy)."
        )
        angle = "Computer Vision & Applied AI"
    elif any(k in focus_lower for k in ("data", "sql", "analytics", "bi", "postgres", "database", "forecast")):
        highlight = (
            "At Selec Controls Pvt. Ltd., I built a LangChain + Groq Text-to-SQL assistant over SQLite to eliminate hallucinated production metrics, "
            "alongside a multimodal RAG system (Flask, FAISS, Gemini) and a scikit-learn TF-IDF diagnostic copilot. I also hold the IBM Data Science Professional Certificate "
            "and built analytics + Gemini insights during my SWE internship at FoundIt."
        )
        angle = "AI/ML & Data Engineering"
    elif any(k in focus_lower for k in ("software", "java", "spring", "full stack", "full-stack", "backend", "it services", "enterprise", "cloud", "consulting", "api")):
        highlight = (
            "At Selec Controls Pvt. Ltd., I build production Python web and AI applications (Flask, FastAPI, Streamlit, SQLite/SQL, RBAC) including an enterprise RAG assistant "
            "and a Text-to-SQL analytics platform. Previously, as a Software Engineer Intern at FoundIt, I built full-stack REST APIs with Java Spring Boot, JavaScript, and MySQL "
            "alongside a Gemini chatbot, and at Roboserv4i I engineered Python/SQLite/AWS RDS data pipelines."
        )
        angle = "Software & AI/ML Engineering"
    else:
        highlight = (
            "At Selec Controls Pvt. Ltd., I shipped SELTALKS—a production multimodal RAG assistant (Flask, Gemini, LangChain, FAISS) with an LLM-as-a-Judge grounding scorer (0–100%), "
            "prompt-injection guards, and a Text-to-SQL production assistant. I also built ScoutAI (FastAPI, Playwright, Gemini->Groq failover) and hold 3 ML publications (including an IEEE Best Paper)."
        )
        angle = "AI/ML & GenAI Engineering"

    if contact.role_type == "hr":
        salutation = f"Dear {greeting},"
        subject = f"Application for {angle} Engineer — {profile['full_name']} ({company.company})"
        opening = (
            f"I am writing to express my interest in {angle} and Python engineering opportunities at {company.company}. "
            f"Your focus on {company.focus_area[:110].rstrip('.')} aligns closely with the production AI systems I build."
        )
    elif contact.role_type == "team_manager":
        salutation = f"Dear {greeting},"
        subject = f"{angle} Engineer (Production RAG, CV & IEEE Best Paper) — {company.company}"
        opening = (
            f"I have been following your engineering team's work at {company.company} in {company.focus_area[:110].rstrip('.')} "
            "and am writing to inquire about contributing to your AI or engineering team."
        )
    else:
        salutation = f"Dear {greeting},"
        subject = f"Production {angle} Engineer — {company.company}"
        opening = (
            f"{company.company}'s work in {company.focus_area[:110].rstrip('.')} aligns closely with my applied AI engineering background, "
            "and I am writing to express my interest in suitable openings on your team."
        )

    body = (
        f"{salutation}\n\n"
        f"{opening}\n\n"
        f"I am a 2026 B.Tech CSE (AIML) graduate from Amity University Mumbai (CGPA 8.54, Rank 23). {highlight}\n\n"
        f"Please find my resume attached for your consideration. I would welcome the opportunity to discuss how I can contribute to {company.company}.\n\n"
        "Sincerely,\n"
        f"{profile['full_name']}\n"
        f"{profile['phone']} | {profile['sender_email']}\n"
        f"LinkedIn: {profile['linkedin']} | GitHub: {profile['github']}"
    )
    validate_email_content(subject, body)
    return DraftEmail(subject=subject, body=body, source="dynamic_template")


def _build_prompt(
    profile: dict[str, Any],
    company: Company,
    contact: Contact,
    base_draft: DraftEmail,
) -> str:
    return (
        "You are writing/refining a tailored job outreach email for Sampurna Roy.\n"
        "STRICT RULES:\n"
        "1. Use ONLY facts present in the Candidate Profile and Base Draft below. Never invent jobs, metrics, degrees, or URLs.\n"
        "2. Tailor the opening and highlight selection specifically to the Target Company's Focus Area and the Recipient's Role Type "
        "(hr = concise qualification + availability; hiring_manager = end-to-end ownership & shipped metrics; team_manager = technical peer-level stack alignment).\n"
        "3. Keep the email concise (130-190 words), formal, polite, and direct—written as an executive-ready cold outreach email (use 'Dear ...' and 'Sincerely,', avoid casual slang or exclamation marks).\n"
        "4. Never include placeholder brackets like [Name] or {Company}.\n"
        "5. Always mention that Sampurna's resume is attached and preserve Sampurna's contact footer.\n"
        "6. Return ONLY a JSON object with exact keys: \"subject\" and \"body\".\n\n"
        f"Target Company: {company.company} ({company.location}, {company.work_mode})\n"
        f"Company Website: {company.website}\n"
        f"Company Focus: {company.focus_area}\n"
        f"Fit Summary: {company.why_sampurna_fits}\n"
        f"Recipient: {contact.name} | Title: {contact.title} | Role Type: {contact.role_type}\n\n"
        f"Candidate Profile JSON:\n{json.dumps(profile, ensure_ascii=False)}\n\n"
        f"Base Subject: {base_draft.subject}\n"
        f"Base Body:\n{base_draft.body}\n"
    )


def _extract_json_object(raw_text: str) -> dict[str, str]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict) or "subject" not in parsed or "body" not in parsed:
        raise ValueError("LLM response missing required subject/body keys.")
    subject = str(parsed["subject"]).strip()
    body = str(parsed["body"]).strip()
    validate_email_content(subject, body)
    return {"subject": subject, "body": body}


def _call_gemini(prompt: str, api_key: str) -> dict[str, str]:
    last_err: Exception | None = None
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.4,
                "responseMimeType": "application/json",
            },
        }
        try:
            resp = _post_json(url, payload, {"Content-Type": "application/json"})
            text = resp["candidates"][0]["content"]["parts"][0]["text"]
            return _extract_json_object(text)
        except (urllib.error.URLError, KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
            last_err = exc
    raise RuntimeError(f"Gemini personalization failed: {last_err}")


def _call_groq(prompt: str, api_key: str) -> dict[str, str]:
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": GROQ_MODEL,
        "temperature": 0.4,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return valid JSON with keys 'subject' and 'body' only."},
            {"role": "user", "content": prompt},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    resp = _post_json(url, payload, headers)
    text = resp["choices"][0]["message"]["content"]
    return _extract_json_object(text)


def refine_draft_with_llm(
    *,
    profile: dict[str, Any],
    company: Company,
    contact: Contact,
    base_draft: DraftEmail,
    gemini_api_key: str | None = None,
    groq_api_key: str | None = None,
) -> DraftEmail:
    """Optionally polish a curated or dynamic draft via Gemini -> Groq failover, falling back safely."""
    gemini_key = gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = groq_api_key if groq_api_key is not None else os.getenv("GROQ_API_KEY", "").strip()
    if not gemini_key and not groq_key:
        return base_draft

    prompt = _build_prompt(profile, company, contact, base_draft)

    if gemini_key:
        try:
            refined = _call_gemini(prompt, gemini_key)
            return DraftEmail(subject=refined["subject"], body=refined["body"], source="gemini")
        except Exception as exc:
            print(f"[llm] Gemini fallback for {company.id}/{contact.email}: {exc}")

    if groq_key:
        try:
            refined = _call_groq(prompt, groq_key)
            return DraftEmail(subject=refined["subject"], body=refined["body"], source="groq")
        except Exception as exc:
            print(f"[llm] Groq fallback for {company.id}/{contact.email}: {exc}")

    return base_draft
