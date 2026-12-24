# tests/test_answers.py
# Checks for reading questions and finding the right sentences. Run: python -m pytest -v

from modules.answer_job import AnswerJob
from modules.chunking import chunk_pages
from modules.evidence import can_answer, split_sentences
from modules.questions import expand, fix_spelling, split_questions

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
