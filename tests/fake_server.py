"""A small chat server for the tests. Its "model" is a Python function."""
import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Seen:
    """What a model gets to see: the text, the question, and which letter stands for which answer."""

    def __init__(self, body):
        self.body, self.content = body, body["messages"][0]["content"]
        self.text = re.match(r"<(text\w*)>\n(.*)\n</\1>\n\nQuestion", self.content, re.S)[2]
        self.question = re.search(r"\nQuestion about the text: (.*)\n", self.content)[1]
        self.order = re.findall(r"^[A-J]\. (.*)$", self.content.split("\nQuestion about the text: ")[-1], re.M)


def reply(seen, letters=None, name="fake-1", said=None, listed=True, **message):
    """A reply in the usual form. letters: probability of each first token."""
    tokens = sorted((letters or {}).items(), key=lambda one: -one[1])
    said = said if said is not None else tokens[0][0] if tokens else ""
    choice = {"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": said, **message}}
    if seen.body.get("logprobs") and listed:
        top = [{"token": t, "logprob": math.log(p) if p else -9999.0} for t, p in tokens[:seen.body["top_logprobs"]]]
        choice["logprobs"] = {"content": [{**top[0], "top_logprobs": top}]}
    return {"model": name, "choices": [choice]}


def knows(sure):
    """A model that gives each answer the probability sure(text)[answer], in every order."""
    def model(seen):
        return reply(seen, {"ABCDEFGHIJ"[i]: sure(seen.text).get(answer, 0) for i, answer in enumerate(seen.order)})
    return model


def number(text):
    """The first number in the text is the probability of yes."""
    p = float((re.findall(r"[01]\.\d+", text) or ["0.3"])[0])
    return {"yes": p, "no": 1 - p}


class FakeServer:
    """with FakeServer(model) as server: server.url, server.bodies, server.headers

    A model may also give (status, content, headers), bytes, or None to hang up.
    """

    def __init__(self, model):
        self.model, self.bodies, self.headers = model, [], []
        self.model_ids = ["fake-1", "fake-2"]

    def __enter__(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self, body):
                fake.headers.append(dict(self.headers))
                status, content, headers = 200, None, {}
                if self.path.endswith("/models"):
                    content = {"data": [{"id": name} for name in fake.model_ids]}
                else:
                    fake.bodies.append(body)
                    content = fake.model(Seen(body))
                    self.close_connection = True
                    if content is None:
                        return  # the server hangs up without a word
                    if isinstance(content, tuple):
                        status, content, *rest = content
                        headers = rest[0] if rest else {}
                data = content if isinstance(content, bytes) else json.dumps(content).encode()
                self.send_response(status)
                for name, value in {"Content-Length": str(len(data)), **headers}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)
                self.close_connection = True

            def do_GET(self):
                self.answer(None)

            def do_POST(self):
                self.answer(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
