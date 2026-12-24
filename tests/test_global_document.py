# tests/test_global_document.py
# Checks for the built-in documentation. Run: python -m pytest -v

import json

import pymupdf
import pytest
from cryptography.fernet import Fernet
from langchain_core.embeddings import Embeddings

import config
from modules import global_document, rag_pipeline
from modules.prompts import NOT_FOUND

WORDS = ["leave", "holiday", "pdf", "size", "language", "capabilit", "docker"]


class FakeEmbeddings(Embeddings):
    """Counts a few words instead of loading the real model (fast)."""

    def embed(self, text, rest):
        numbers = [float(text.lower().count(word)) for word in WORDS] + rest
        length = sum(n * n for n in numbers) ** 0.5
        return [n / length for n in numbers]

    # rest: texts without any of the words above are far apart from questions without them
    def embed_query(self, text):
        return self.embed(text, [0.01, 0.0])

    def embed_documents(self, texts):
        return [self.embed(text, [0.0, 0.01]) for text in texts]


def make_pdf(*blocks, rows=()):
    """One page: each block is a paragraph, rows is a two-column table with lines around it."""
    pdf = pymupdf.open()
    page, y = pdf.new_page(), 60
    for block in blocks:
        page.insert_text((50, y), block, fontsize=9)
        y += 40
    for left, right in rows:
        for x, text in ((50, left), (250, right)):
            page.draw_rect(pymupdf.Rect(x, y, x + 200, y + 20))
            page.insert_text((x + 5, y + 13), text, fontsize=9)
        y += 20
    return pdf.tobytes()


DOCS = make_pdf("1. Product purpose", "KnowFlow AI is a web application. It answers questions about PDFs.",
                "2. Core capabilities", "It searches PDFs. It shows sources.",
                "3. Supported inputs and limits",
                rows=[("Item", "Rule"), ("File size", "Up to 10 MB."), ("Language", "English.")])
POLICY = make_pdf("Leave policy: 20 days of leave. Holiday leave needs approval.")


@pytest.fixture
def stores():
    model = FakeEmbeddings()
    return (rag_pipeline.build_index([("policy.pdf", POLICY)], model)[0],
            global_document.build_global_store(DOCS, model))


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setattr(rag_pipeline, "generate_answer", lambda *args: "from the AI")

    def run(question, user, built_in):
        load_global = (lambda: built_in) if built_in else None
        answer, sources = rag_pipeline.ask(question, user, lambda: None, lambda m: None, lambda t: None, load_global)
        return answer, {source["doc_name"] for source in sources}
    return run


def test_sentences_and_table_rows_become_lines():
    lines = {(line["section"], line["text"]) for line in global_document.read_lines(DOCS)}
    assert ("Product purpose", "It answers questions about PDFs.") in lines
    assert ("Supported inputs and limits", "File size: Up to 10 MB.") in lines


def test_documentation_answers_without_uploads(stores, ask):
    built_in = stores[1]
    assert ask("What is KnowFlow AI?", None, built_in)[0].startswith("KnowFlow AI is a web application.")
    assert ask("What are its main features?", None, built_in)[0] == "It searches PDFs. It shows sources."
    assert ask("what is the max file size", None, built_in) == ("**File size:** Up to 10 MB.", {config.GLOBAL_DOC_LABEL})


def test_missing_facts_are_not_invented(stores, ask):
    for question in ("does it use docker?", "who created KnowFlow AI?", "what is the capital of France?"):
        assert ask(question, None, stores[1]) == (NOT_FOUND, set())


def test_uploads_and_documentation_never_mix(stores, ask):
    label = config.GLOBAL_DOC_LABEL
    assert ask("how many leave days?", *stores)[1] == {"policy.pdf"}
    assert ask("Summarize the key points", *stores)[1] == {"policy.pdf"}
    assert ask("what is the file size limit of this application?", *stores)[1] == {label}
    assert ask("What are its main features?", *stores)[1] == {label}  # a suggested question


def test_both_sources_only_when_asked(stores, ask):
    answer, names = ask("compare my leave policy with KnowFlow AI file size", *stores)
    assert names == {"policy.pdf", config.GLOBAL_DOC_LABEL}
    assert "**Your documents:** Leave policy: 20 days of leave." in answer and "Up to 10 MB" in answer


def test_switched_off_documentation_is_never_used(stores, ask):
    assert ask("What is KnowFlow AI?", stores[0], None)[1] <= {"policy.pdf"}


def test_removing_uploads_leaves_the_documentation(stores, ask):
    assert ask("how many leave days?", stores[0], stores[1])[1] == {"policy.pdf"}
    assert ask("what is the max file size", None, stores[1])[1] == {config.GLOBAL_DOC_LABEL}


def test_sources_hide_the_documentation_text(stores):
    _, sources = rag_pipeline.ask("what is the max file size", None, lambda: None, lambda m: None,
                                  lambda t: None, lambda: stores[1])
    assert sources and "10 MB" not in json.dumps(sources)


def test_who_are_you(stores, ask):
    for question in ("who are you", "What are you?", "are you a bot", "what can you do"):
        answer, names = ask(question, *stores)
        assert answer.startswith("I'm KnowFlow AI, an AI assistant") and not names


def test_short_reactions_are_not_searched(stores, ask):
    for text in ("okay", "Ok.", "k", "okkk", "hmm", "cool, got it!", "yes", "no", "👍", "ok nice"):
        assert ask(text, *stores) == (rag_pipeline.OKAY, set())
    for text in ("ok thanks", "no thank you", "okay, thanks a lot"):
        assert ask(text, *stores) == (rag_pipeline.THANKS, set())
    for text in ("ok what is the max file size of this app", "is it good"):
        assert ask(text, *stores)[0] not in (rag_pipeline.OKAY, rag_pipeline.THANKS)


def test_unknown_people_are_not_invented(stores, ask):
    assert ask("who is virat kohli", stores[0], stores[1]) == (NOT_FOUND, set())


def test_good_answer_is_kept(stores, monkeypatch):
    good = "Employees get twenty days of leave and holiday leave always needs approval from the manager first."
    for reply, expected in ((f"{good}\n\n{NOT_FOUND}", good), (NOT_FOUND, NOT_FOUND), (f"Yes. {NOT_FOUND}", NOT_FOUND)):
        monkeypatch.setattr(rag_pipeline, "generate_answer", lambda *args: reply)
        answer, _ = rag_pipeline.ask("why is holiday special?", stores[0], lambda: None, lambda m: None, lambda t: None)
        assert answer == expected


def test_pronouns(monkeypatch):
    monkeypatch.setattr(config, "USES_SHE", ["asha"])
    fix = rag_pipeline.fix_pronouns
    asha, ravi = "Asha Rao. Tester. Skills: Python.", "Ravi Kumar. Tester. Skills: Python."
    assert fix("He has skills. His skills help him.", "who is asha", asha) == "She has skills. Her skills help her."
    assert fix("He tests. It is his.", "summarize", asha) == "She tests. It is hers."
    # Someone else: no guessing, so the name is repeated
    assert fix("He has skills. Her tools suit her.", "who is ravi", ravi) == "Ravi has skills. Ravi's tools suit Ravi."
    assert fix("He tests.", "tell me about ravi", "RAVI KUMAR, tester") == "Ravi tests."
    assert fix("He tests.", "tell me about the policy", "The policy. " + ravi) == "The person tests."
    assert fix("She tests.", "summarize", ravi) == "The person tests."
    assert fix("He tests.", "who is ravi", ravi + asha) == "Ravi tests."
    # The PDF says it itself, or the words are copied from it
    assert fix("He tests well.", "who is ravi", ravi + " He leads.") == "He tests well."
    assert fix('Asha wrote "I think he did well".', "who is asha", asha + " I think he did well") \
        == 'Asha wrote "I think he did well".'
    assert fix("The theme is here.", "who is ravi", ravi) == "The theme is here."


def test_pronouns_never_switch_while_writing():
    text, pdf = "Yoha is a tester. He has skills. His tools suit him well.", "Yoha Example. Tester."
    end = rag_pipeline.fix_pronouns(text, "who is yoha", pdf)
    for length in range(len(text)):
        shown = rag_pipeline.fix_while_writing(text[:length], "who is yoha", pdf)
        assert end.startswith(shown) or shown.split()[-1].lower() in ("h", "hi", "s", "sh")


def test_pdf_opens_only_with_the_right_key(tmp_path, monkeypatch):
    key = Fernet.generate_key()
    path = tmp_path / "doc.enc"
    path.write_bytes(Fernet(key).encrypt(DOCS))
    monkeypatch.setattr(config, "GLOBAL_DOC_FILE", str(path))
    assert b"%PDF" not in path.read_bytes()
    monkeypatch.setattr(global_document.st, "secrets", {"global_document": {"key": key.decode()}})
    assert global_document.load_pdf_bytes() == DOCS
    monkeypatch.setattr(global_document.st, "secrets", {"global_document": {"key": Fernet.generate_key().decode()}})
    assert global_document.load_pdf_bytes() is None
    monkeypatch.setattr(global_document.st, "secrets", {})
    assert global_document.load_pdf_bytes() is None
