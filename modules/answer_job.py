# modules/answer_job.py
# Writes one answer in the background, so it goes on while the visitor looks at another page.

import threading


class Stopped(Exception):
    """The chat was deleted, so nobody needs this answer any more."""


class AnswerJob(threading.Thread):
    def __init__(self, work):
        """work(on_step, on_text) makes the answer and returns (answer, sources)."""
        super().__init__(daemon=True)
        self.work = work
        self.steps = []      # what has been done so far, e.g. "Searching your documents"
        self.text = ""       # the answer as far as it is written
        self.result = None   # (answer, sources) when it is ready
        self.stopped = False

    def run(self):
        try:
            self.result = self.work(self.on_step, self.on_text)
        except Stopped:
            pass
        except Exception as error:
            print(f"Answer failed: {error!r}")  # for the owner, in the app's log
            self.result = ("Sorry, something went wrong while writing this answer. Please ask again.", [])

    def on_step(self, message):
        self.check()
        self.steps.append(message)

    def on_text(self, text):
        self.check()
        self.text = text

    def check(self):
        if self.stopped:
            raise Stopped
