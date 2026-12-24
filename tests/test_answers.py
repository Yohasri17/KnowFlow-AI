# tests/test_answers.py
# Checks for reading questions and finding the right sentences. Run: python -m pytest -v

from langchain_core.documents import Document

from modules.answer_job import AnswerJob
from modules.chunking import chunk_pages
from modules.evidence import can_answer, find_place, is_private, split_sentences
from modules.questions import expand, fix_spelling, split_questions
from modules.rag_pipeline import fix_names

PAGE = {"doc_name": "a.pdf", "page": 1,
        "text": "LEAVE\nEmployees get 18 days of leave.\n\nSALARY\nSalary is paid on the 28th."}


def test_messy_questions_are_understood():
    assert expand("wht is ur exp").startswith("what is")
    assert fix_spelling("certifcations", {"certifications"}) == "certifications"
    assert len(split_questions("who is meera? what does she do")) == 2


def test_chunks_stay_inside_their_section():
    chunks = chunk_pages([PAGE])
    assert [chunk.metadata["heading"] for chunk in chunks] == ["LEAVE", "SALARY"]
    assert split_sentences(chunks[0]) == ["Employees get 18 days of leave."]


def test_wrong_kind_of_sentence_is_not_quoted():
    assert not can_answer("who built the fort", "The fort was built to protect the road.")
    assert can_answer("who built the fort", "King Virendra began the building in 1542.")
    assert not can_answer("what is the current job", "meera@example.com")
    assert can_answer("what is the email", "meera@example.com")


def test_background_answer():
    def work(on_step, on_text):
        on_step("Searching")
        on_text("18")
        return "18 days", []

    job = AnswerJob(work)
    job.start()
    job.join(5)
    assert (job.steps, job.text, job.result) == (["Searching"], "18", ("18 days", []))

    deleted = AnswerJob(work)
    deleted.stopped = True  # its chat was deleted
    deleted.start()
    deleted.join(5)
    assert deleted.result is None


def test_only_the_place_is_shown():
    text = "ASHA RAO\nTester\nPune, India | +91 90000 00000 | asha@example.com\nSKILLS\nPython"
    store = type("Store", (), {})()
    store.docstore = type("Docs", (), {"_dict": {1: Document(page_content=text, metadata={"page": 1})}})()
    for question in ("she from", "asha from?", "where does she live", "location"):
        assert find_place(question, store)[0][0] == "Asha Rao's location in the document is Pune, India."
    assert find_place("from which state", store)[0][0].endswith("The document does not name the state.")
    assert find_place("pune?", store)[0][0].startswith("Yes. ")
    assert not find_place("ravi from?", store) and not find_place("where did she study", store)
    assert is_private("tester", text) and not is_private("contact details", text)


def test_company_number_is_kept():
    assert fix_names("Asha works at Pillar.", "3Pillar, Pune") == "Asha works at 3Pillar."
    assert fix_names("Pillar and 3Pillar", "3Pillar, Pune") == "3Pillar and 3Pillar"
