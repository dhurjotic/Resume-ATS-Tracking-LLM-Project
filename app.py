import streamlit as st
import google.generativeai as genai
import logging
import os
import PyPDF2 as pdf
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv() ## load all our environment variables


class ConfigurationError(Exception):
    """Raised when the app is missing configuration it needs to run."""


class PdfExtractionError(Exception):
    """Raised when no usable text can be read from the uploaded resume."""


class GeminiResponseError(Exception):
    """Raised when the Gemini API call fails or returns no usable content."""


def configure_gemini():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ConfigurationError(
            "GOOGLE_API_KEY is not set. Add it to your .env file or environment."
        )
    genai.configure(api_key=api_key)

# Gemini Pro Response
def get_gemini_repsonse(input):
    # Assigning the Model
    model=genai.GenerativeModel('gemini-pro')
    try:
        response=model.generate_content(input)
    except Exception as exc:
        logger.exception("Gemini content generation failed")
        raise GeminiResponseError(f"Gemini request failed: {exc}") from exc

    try:
        text = response.text
    except ValueError as exc:
        # google-generativeai raises when the candidate has no text part,
        # e.g. the prompt or the response was blocked by a safety filter.
        logger.exception("Gemini response contained no text part")
        raise GeminiResponseError(
            f"Gemini returned no usable content: {exc}"
        ) from exc

    if not text.strip():
        raise GeminiResponseError(
            "Gemini returned an empty response. The prompt may have been blocked; "
            "try again with a different resume or job description."
        )
    return text

# Extract and concatenate text from all pages of the given PDF file
def input_pdf_text(uploaded_file):
    try:
        reader=pdf.PdfReader(uploaded_file)
        pages = reader.pages
    except Exception as exc:
        logger.exception("Unable to open uploaded PDF")
        raise PdfExtractionError(
            f"Could not read the uploaded file as a PDF: {exc}"
        ) from exc

    extracted = []
    failed_pages = []
    # Iterate through all the pages
    for number, page in enumerate(pages, start=1):
        try:
            # Extracting the text
            page_text = page.extract_text()
        except Exception:
            logger.exception("Failed to extract text from page %d", number)
            failed_pages.append(number)
            continue
        if page_text and page_text.strip():
            extracted.append(page_text)
        else:
            failed_pages.append(number)

    if failed_pages:
        logger.warning(
            "No text extracted from page(s): %s",
            ", ".join(str(number) for number in failed_pages),
        )

    if not extracted:
        raise PdfExtractionError(
            "No text could be extracted from the resume. Scanned or image-only "
            "PDFs are not supported."
        )
    return "\n".join(extracted)

#Prompt Template --> The Better the prompt better is the result
input_prompt="""
Hey Act Like a skilled or very experienced ATS(Application Tracking System) with a deep understanding of the tech field, software engineering, data science, data analysis and big data engineering. Your task is to evaluate the resume based on the given job description.
You must consider the job market is very competitive and you should provide the best assistance for improving the resumes. Assign the percentage Matching based on the Job description and the missing keywords with high accuracy.  
resume:{text}
description:{jd}

I want the response in one single string having the structure
{{"JD Match":"%","MissingKeywords:[]","Profile Summary":""}}
"""

## Creating the Streamlit App
st.title("Smart ATS")
st.text("Improve Your Resume ATS")
jd=st.text_area("Paste the Job Description")
uploaded_file=st.file_uploader("Upload Your Resume",type="pdf",help="Please uplaod the pdf")

submit = st.button("Submit")

if submit:
    if uploaded_file is None:
        st.error("Please upload your resume as a PDF before submitting.")
    elif not jd.strip():
        st.error("Please paste the job description before submitting.")
    else:
        try:
            configure_gemini()
            text = input_pdf_text(uploaded_file)
            response = get_gemini_repsonse(input_prompt.format(text=text, jd=jd))
        except (ConfigurationError, PdfExtractionError, GeminiResponseError) as exc:
            st.error(str(exc))
        except Exception as exc:
            logger.exception("Unexpected failure while evaluating the resume")
            st.error(f"Unexpected error while evaluating the resume: {exc}")
        else:
            st.subheader("Result")
            st.write(response)
