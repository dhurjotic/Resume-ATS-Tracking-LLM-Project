import io
from unittest.mock import MagicMock

import PyPDF2
import pytest

import app


class FakePage:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


class FakeReader:
    def __init__(self, pages):
        self.pages = pages


def make_pdf_bytes(num_pages, width=200, height=200):
    writer = PyPDF2.PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=width, height=height)
    buffer = io.BytesIO()
    writer.write(buffer)
    buffer.seek(0)
    return buffer


def test_configure_genai_uses_api_key_from_environment(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(app, "load_dotenv", MagicMock())
    configure = MagicMock()
    monkeypatch.setattr(app.genai, "configure", configure)

    app.configure_genai()

    app.load_dotenv.assert_called_once_with()
    configure.assert_called_once_with(api_key="test-key")


def test_configure_genai_passes_none_when_key_missing(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(app, "load_dotenv", MagicMock())
    configure = MagicMock()
    monkeypatch.setattr(app.genai, "configure", configure)

    app.configure_genai()

    configure.assert_called_once_with(api_key=None)


def test_get_gemini_repsonse_returns_model_text(monkeypatch):
    model = MagicMock()
    model.generate_content.return_value = MagicMock(text="42% match")
    model_factory = MagicMock(return_value=model)
    monkeypatch.setattr(app.genai, "GenerativeModel", model_factory)

    assert app.get_gemini_repsonse("a prompt") == "42% match"
    model_factory.assert_called_once_with("gemini-pro")
    model.generate_content.assert_called_once_with("a prompt")


def test_get_gemini_repsonse_propagates_model_errors(monkeypatch):
    model = MagicMock()
    model.generate_content.side_effect = RuntimeError("quota exceeded")
    monkeypatch.setattr(app.genai, "GenerativeModel", MagicMock(return_value=model))

    with pytest.raises(RuntimeError, match="quota exceeded"):
        app.get_gemini_repsonse("a prompt")


def test_input_pdf_text_concatenates_every_page(monkeypatch):
    reader_factory = MagicMock(
        return_value=FakeReader([FakePage("page one "), FakePage("page two")])
    )
    monkeypatch.setattr(app.pdf, "PdfReader", reader_factory)

    uploaded_file = object()
    assert app.input_pdf_text(uploaded_file) == "page one page two"
    reader_factory.assert_called_once_with(uploaded_file)


def test_input_pdf_text_returns_empty_string_for_pdf_without_pages(monkeypatch):
    monkeypatch.setattr(app.pdf, "PdfReader", MagicMock(return_value=FakeReader([])))

    assert app.input_pdf_text(object()) == ""


def test_input_pdf_text_stringifies_pages_without_extractable_text(monkeypatch):
    monkeypatch.setattr(
        app.pdf,
        "PdfReader",
        MagicMock(return_value=FakeReader([FakePage(None), FakePage("tail")])),
    )

    # str() is applied to whatever the page yields, so a page without text
    # contributes the literal "None".
    assert app.input_pdf_text(object()) == "Nonetail"


def test_input_pdf_text_reads_a_real_pdf_file():
    assert app.input_pdf_text(make_pdf_bytes(2)) == ""


def test_input_pdf_text_raises_on_non_pdf_input():
    with pytest.raises(Exception):
        app.input_pdf_text(io.BytesIO(b"definitely not a pdf"))


def test_input_prompt_formats_resume_and_job_description():
    filled = app.input_prompt.format(text="my resume", jd="my job description")

    assert "resume:my resume" in filled
    assert "description:my job description" in filled
    # The requested JSON envelope survives formatting with single braces.
    assert '{"JD Match":"%","MissingKeywords:[]","Profile Summary":""}' in filled


@pytest.fixture
def streamlit_stub(monkeypatch):
    stub = MagicMock()
    stub.text_area.return_value = "job description"
    monkeypatch.setattr(app, "st", stub)
    monkeypatch.setattr(app, "configure_genai", MagicMock())
    return stub


def test_main_renders_inputs_without_calling_the_model(streamlit_stub, monkeypatch):
    streamlit_stub.button.return_value = False
    streamlit_stub.file_uploader.return_value = None
    gemini = MagicMock()
    monkeypatch.setattr(app, "get_gemini_repsonse", gemini)

    app.main()

    app.configure_genai.assert_called_once_with()
    streamlit_stub.title.assert_called_once_with("Smart ATS")
    streamlit_stub.text_area.assert_called_once_with("Paste the Job Description")
    streamlit_stub.file_uploader.assert_called_once_with(
        "Upload Your Resume", type="pdf", help="Please uplaod the pdf"
    )
    gemini.assert_not_called()
    streamlit_stub.subheader.assert_not_called()


def test_main_shows_response_when_resume_submitted(streamlit_stub, monkeypatch):
    streamlit_stub.button.return_value = True
    streamlit_stub.file_uploader.return_value = "resume.pdf"
    extract = MagicMock(return_value="extracted resume")
    gemini = MagicMock(return_value="the verdict")
    monkeypatch.setattr(app, "input_pdf_text", extract)
    monkeypatch.setattr(app, "get_gemini_repsonse", gemini)

    app.main()

    extract.assert_called_once_with("resume.pdf")
    gemini.assert_called_once_with(app.input_prompt)
    streamlit_stub.subheader.assert_called_once_with("the verdict")


def test_main_skips_the_model_when_no_resume_uploaded(streamlit_stub, monkeypatch):
    streamlit_stub.button.return_value = True
    streamlit_stub.file_uploader.return_value = None
    gemini = MagicMock()
    extract = MagicMock()
    monkeypatch.setattr(app, "input_pdf_text", extract)
    monkeypatch.setattr(app, "get_gemini_repsonse", gemini)

    app.main()

    extract.assert_not_called()
    gemini.assert_not_called()
    streamlit_stub.subheader.assert_not_called()
