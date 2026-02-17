from flask import Flask, render_template, request, jsonify
import os
import json
import re

from services.parser import extract_text_from_pdf
from services.embedder import chunk_text, create_embeddings, embed_query
from services.retriever import (
    create_faiss_index,
    retrieve_top_chunks,
    calculate_similarity_score
)
from services.analyzer import analyze_resume

from utils.logger import get_logger

app = Flask(__name__)
logger = get_logger(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ======================================================
# 🔹 Core Resume Processing Logic (Reusable Function)
# ======================================================
def process_resume(resume_file, jd_file=None, jd_text_input=None):

    logger.info("Starting resume analysis")

    if not resume_file or resume_file.filename == "":
        raise ValueError("Resume file missing")

    # Save Resume
    resume_path = os.path.join(app.config["UPLOAD_FOLDER"], resume_file.filename)
    resume_file.save(resume_path)
    logger.info("Resume saved successfully")

    resume_text = extract_text_from_pdf(resume_path)

    # Determine JD Source
    if jd_file and jd_file.filename != "":
        jd_path = os.path.join(app.config["UPLOAD_FOLDER"], jd_file.filename)
        jd_file.save(jd_path)
        job_description = extract_text_from_pdf(jd_path)
        logger.info("JD PDF processed")
    elif jd_text_input:
        job_description = jd_text_input
        logger.info("JD text input used")
    else:
        raise ValueError("Job Description missing")

    # Chunk Resume
    chunks = chunk_text(resume_text)
    logger.info(f"Created {len(chunks)} chunks")

    # Embeddings
    embeddings, vocab = create_embeddings(chunks, job_description)
    jd_embedding = embed_query(job_description, vocab)

    # Similarity Score
    match_score = calculate_similarity_score(jd_embedding, embeddings)

    # FAISS Retrieval
    index = create_faiss_index(embeddings)
    top_chunks = retrieve_top_chunks(jd_embedding, index, chunks)

    # AI Analysis
    raw_result = analyze_resume(top_chunks, job_description)

    try:
        json_match = re.search(r"\{.*\}", raw_result, re.DOTALL)

        if json_match:
            parsed_result = json.loads(json_match.group())
        else:
            raise ValueError("No valid JSON found")

    except Exception as e:
        logger.error("Failed to parse LLM response", exc_info=True)
        parsed_result = {
            "strengths": [],
            "missing_skills": [],
            "suggestions": [],
            "error": raw_result
        }

    parsed_result["match_score"] = round(match_score, 2)

    logger.info(f"Final Score: {parsed_result['match_score']}")

    return parsed_result


# ======================================================
# 🔹 Web Route
# ======================================================
@app.route("/", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        try:
            result = process_resume(
                resume_file=request.files.get("resume"),
                jd_file=request.files.get("jd_file"),
                jd_text_input=request.form.get("job_description", "").strip()
            )

            return render_template("result.html", result=result)

        except Exception as e:
            logger.error("Error in web route", exc_info=True)
            return render_template("upload.html", error=str(e))

    return render_template("upload.html")


# ======================================================
# 🔹 API Endpoint (Professional Addition)
# ======================================================
@app.route("/api/analyze", methods=["POST"])
def analyze_api():
    try:
        result = process_resume(
            resume_file=request.files.get("resume"),
            jd_file=request.files.get("jd_file"),
            jd_text_input=request.form.get("job_description", "").strip()
        )

        return jsonify({
            "status": "success",
            "data": result
        })

    except Exception as e:
        logger.error("Error in API route", exc_info=True)
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400


if __name__ == "__main__":
    if not os.path.exists("uploads"):
        os.makedirs("uploads")

if __name__ == "__main__":
    app.run()

