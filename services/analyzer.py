import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def analyze_resume(context_chunks, job_description):
    context = "\n".join(context_chunks)

    prompt = f"""
You are an ATS resume evaluation system.

Compare the resume with the job description.

Resume:
{context}

Job Description:
{job_description}

IMPORTANT:
Return ONLY valid JSON.
Do NOT include explanations.
Do NOT include markdown.
Do NOT wrap with ```json.
Do NOT add any text before or after the JSON.

Return EXACTLY this structure:

{{
  "strengths": ["point1", "point2"],
  "missing_skills": ["skill1", "skill2"],
  "suggestions": ["suggestion1", "suggestion2"]
}}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You only output valid JSON."},
            {"role": "user", "content": prompt}
        ],
        temperature=0  # 🔥 makes output deterministic
    )

    return response.choices[0].message.content.strip()
