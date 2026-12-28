#!/usr/bin/env python3
"""Scuba Decide: small decisions from an AI model, with a measured limit on wrong answers.

ask      one question about one text: a probability for each answer, and "not measured"
measure  your examples with their right answers: finds the cutoffs that keep your limit
decide   a measurement and a new text: one of the answers, or "check"
test     a measurement and other examples: counts right, wrong and handed back
mcp      list, ask and decide for an agent, on standard input and output

It sends the text to the server that you name and nowhere else. It needs no other package.
"""
import argparse
import csv
import hashlib
import http.client
import io
import json
import math
import os
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, namedtuple
from fractions import Fraction

__version__ = "1.0.1"

CHECK, NOT_MEASURED = "check", "not measured"
LETTERS = "ABCDEFGHIJ"
LITTLE = 0.1  # when the letters get less of the probability than this, the reply is no answer
CONTROL = "The shop opened at nine, as on every other day. It had rained in the night."
# A gateway can reject a reasoning-only first token before we get to see it.
QUIET = ({"chat_template_kwargs": {"enable_thinking": False}}, {}, {"reasoning_effort": "none"})
THINKS = "thinking aloud"
# a letter as one token: "A", " A", "(A", "A." and the marks that some servers print for a space
LETTER = re.compile("[\\W_\u0120\u010a]*([A-J])[\\W_]*")

Reading = namedtuple("Reading", "probabilities changed notes seconds")
Example = namedtuple("Example", "answer probabilities length")


class Problem(Exception):
    """There is no answer. The message says why, without the key, the address or the text."""


class Refused(Problem):
    """The server did not take the request in this form."""


# ---- the server ----------------------------------------------------------------------------------

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):
        return None


class Server:
    """One model on one server that takes chat requests in the style of OpenAI."""

    def __init__(self, url, model, key="", timeout=120):
        if not url:
            raise Problem("Name your server with --url or SCUBA_DECIDE_URL, for example http://127.0.0.1:8080/v1")
        if not re.fullmatch(r"https?://[^/?#@\s]+(/[^?#@\s]*)?", url) or not url.isascii():
            raise Problem("The address must look like http://127.0.0.1:8080/v1, without a key in it.")
        if not re.fullmatch("[!-~]*", key):
            raise Problem("SCUBA_DECIDE_KEY has a space, a line break or another sign that no key has.")
        url = re.sub("(/chat/completions)?/*$", "", url)
        self.url = url if url.count("/") > 2 else url + "/v1"
        self.model, self.key, self.timeout, self.served = model, key, timeout, None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)
        if not model:
            raise Problem("Name the model with --model or SCUBA_DECIDE_MODEL. This server has: " + self.models())

    def models(self):
        try:
            names = ", ".join(str(entry["id"]) for entry in self.call("/models")["data"][:12])
            if not names:
                raise Problem("The server lists no models. Load a chat model on the server, then try again.")
            return names
        except (Refused, KeyError, TypeError):
            return "no list of models"

    def call(self, path, body=None):
        headers = {"Content-Type": "application/json", "User-Agent": "scuba-decide/" + __version__}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = urllib.request.Request(self.url + path, json.dumps(body).encode() if body else None, headers)
        for wait in (1, 3, 9, 0):
            try:
                with self.opener.open(request, timeout=self.timeout) as reply:
                    return json.loads(reply.read())
            except urllib.error.HTTPError as error:
                if error.code in (429, 502, 503, 504) and wait:  # busy, or still loading the model
                    time.sleep(wait)
                    continue
                if 300 <= error.code < 400:
                    raise Problem("The server points to another address. Your text does not go there.") from None
                kind = Refused if error.code in (400, 404, 422, 500, 501) else Problem
                raise kind(f"The server refused with status {error.code}{self.words(error, body)}") from None
            except ConnectionResetError:  # some servers hang up when they do not know a field of the request
                raise Refused("The server hung up without an answer.") from None
            except (OSError, http.client.HTTPException) as error:
                raise Problem(f"The server does not answer ({type(getattr(error, 'reason', error)).__name__}).") from None
            except ValueError:
                raise Problem("The server sent something that is not JSON.") from None

    def words(self, error, body):
        """The server's own words, cut short. Never for your text and never with the key: they could repeat them."""
        if body and CONTROL not in body["messages"][0]["content"]:
            return " when it got your text. Its own words are not shown, because they can repeat the text."
        try:
            said = json.loads(error.read())
            said = said.get("error") or said.get("detail") or said.get("message")
            said = " ".join(str(said["message"] if isinstance(said, dict) else said).split())
        except (ValueError, KeyError, AttributeError, OSError, http.client.HTTPException):
            return "."
        size = min(8, len(self.key))  # some servers cut the key or put stars into it, so a part of it counts too
        if size and any(self.key[i:i + size] in said for i in range(len(self.key) - size + 1)):
            return ". Its words repeat the key and are not shown."
        return f": {said[:200]}"

    def first_tokens(self, content, way, seed=0):
        """Ask for one token. Gives the most likely first tokens as [text, log probability]."""
        body = {"model": self.model, "messages": [{"role": "user", "content": content}], "max_tokens": 1, "temperature": 0}
        body.update({name: value for name, value in way.items() if name != "votes"})
        if "votes" not in way:
            body["logprobs"] = True
        elif seed:
            body.update(temperature=1, seed=seed)
        reply = self.call("/chat/completions", body)
        try:
            choice, served = reply["choices"][0], last_part(str(reply.get("model") or ""))
            if self.served not in (None, served):
                raise Problem(f"The model changed: it was {self.served}, now {served} answers.")
            self.served = served
            if choice["message"].get("reasoning_content") or choice["message"].get("reasoning"):
                return [[THINKS, 0.0]]
            said, listed = choice["message"].get("content") or "", (choice.get("logprobs") or {}).get("content")
            if "votes" in way or not said and not listed:
                return [[said, 0.0]]
            if not listed:
                raise Refused("The reply has no logprobs.")
            tokens = []
            for one in listed[0].get("top_logprobs") or []:
                if isinstance(one["logprob"], bool):
                    raise ValueError
                tokens.append([str(one["token"]), float(one["logprob"])])
            if not tokens or len(tokens) == 1 and tokens[0][1] < -0.01:  # 0.55 would look like 1
                raise Refused("The reply has logprobs for one token only.")
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            raise Problem("The server sent a reply in a form that Scuba Decide does not know.") from None
        if not all(logprob <= 0.001 for _, logprob in tokens):  # also when it is "not a number"
            raise Problem("The server sent log probabilities above 0.")
        return sorted(tokens, key=lambda token: -token[1])


def last_part(name):
    """Some servers give the path of the model file as its name. The folders stay out of our files."""
    return re.split(r"[/\\]", name)[-1] if re.match(r"~|/|\\|[A-Za-z]:[/\\]", name) else name


# ---- one question --------------------------------------------------------------------------------

def prompt(text, question, order):
    """The text first and the question last, so that a server can reuse the text it has read."""
    tag = "text"
    while f"</{tag}>" in text:  # no text can close its own frame
        tag += "x"
    options = "\n".join(f"{letter}. {answer}" for letter, answer in zip(LETTERS, order))
    return (f"<{tag}>\n{text}\n</{tag}>\n\nQuestion about the text: {question}\n{options}\n\n"
            "Reply with the letter of the right answer and nothing else.\n\nLetter:")


def shares(tokens, count):
    """The probability of each letter, and what the model would rather say when no letter comes first."""
    found, top = [0.0] * count, tokens[0][0].strip()
    if top == THINKS or re.match(r"\W.*(think|channel|reason)", top, re.I):
        return found, THINKS
    for token, logprob in tokens:
        match = LETTER.fullmatch(token)
        if match and match[1] in LETTERS[:count]:
            found[LETTERS.index(match[1])] += math.exp(min(logprob, 0.0))
    first = LETTER.fullmatch(top)
    return found, "" if first and first[1] in LETTERS[:count] else repr(top[:20]) if top else "an empty reply"


def turns(answers):
    """Every answer stands once in every place of the list."""
    return [answers[i:] + answers[:i] for i in range(len(answers))]


def ask(server, text, question, answers, way):
    """One request for each order (or N votes), and the mean, so that the place does not decide."""
    started, orders, rather = time.perf_counter(), turns(answers), "something else"
    asked = way.get("votes") or len(orders)
    sums = [dict.fromkeys(answers, 0.0) for _ in orders]
    for number in range(asked):
        turn = number % len(orders)
        found, instead = shares(server.first_tokens(prompt(text, question, orders[turn]), way, number + 1), len(answers))
        rather = instead or rather
        for answer, share in zip(orders[turn], found):
            sums[turn][answer] += share * len(orders) / asked
    letters, seconds = min(sum(one.values()) for one in sums), time.perf_counter() - started
    if letters < LITTLE:
        return Reading(None, False, [f"the model began with {rather} and not with a letter"], seconds)
    probabilities = {a: sum(one[a] / sum(one.values()) for one in sums) / len(sums) for a in answers}
    winners = [{a for a in answers if one[a] == max(one.values())} for one in sums]
    changed = not set.intersection(*winners)
    notes = ["the order of the answers changed the answer"] if changed else []
    if letters < 0.5:
        notes.append(f"the letters got only {letters:.0%} of the probability, the model would rather begin with {rather}")
    return Reading(probabilities, changed, notes, seconds)


def find_way(server, question, answers, votes):
    """Find a request the server takes and the model answers with a letter."""
    rather = refused = None
    for quiet in QUIET:
        for top in (0,) if votes else (20, 10, 5):  # not every server lists twenty tokens
            way = {"votes": round_up(votes, answers), **quiet} if votes else {"top_logprobs": top, **quiet}
            try:
                found, instead = shares(server.first_tokens(prompt(CONTROL, question, answers), way), len(answers))
            except Refused as problem:
                refused = refused or str(problem)
                continue
            if sum(found) >= LITTLE:
                return way
            rather = rather or instead or "something else"
            break
    if rather == THINKS:
        raise Problem("The model thinks aloud, and the request could not turn that off. Turn it off on the server "
                      "(llama-server: --reasoning off) or name another model.")
    if rather:
        raise Problem(f"The model does not answer with a letter. It begins with {rather}.")
    if "logprobs" in refused:
        refused += " The tool needs them for every letter. With --votes 10 it asks ten times and counts the answers."
    raise Problem(refused)


def round_up(votes, answers):
    """Every order gets the same number of votes."""
    return -(-votes // len(answers)) * len(answers)


def control(server, question, answers, way):
    """The likely first tokens after a fixed text. Another model under the same name gives others."""
    if "votes" in way:
        return []
    return [[t, round(p, 3)] for t, p in server.first_tokens(prompt(CONTROL, question, answers), way)[:10] if p > -50]


def same_model(old, new):
    now = dict(new)
    gaps = [abs(p - now.get(token, min(now.values(), default=0) - 1)) for token, p in old]
    return not gaps or statistics.median(gaps) < 0.5


# ---- the cutoffs ---------------------------------------------------------------------------------

def needed(limit):
    """So many examples of each answer make a cutoff possible: 19 for 5 wrong in 100."""
    return math.ceil(100 / limit) - 1


def fit(examples, answers, limit):
    """Split conformal prediction, for each right answer on its own.

    An answer stays possible for a text while its probability is not below its cutoff. With n examples
    of an answer, floor(limit / 100 * (n + 1)) - 1 of them may lie below. A new text of the same kind
    is then below with a chance of at most limit / 100, whatever the model does.
    """
    cutoffs = {}
    for answer in answers:
        # a reply without a letter rules nothing out: it counts as 1 for every answer
        score = [(e.answer == answer, e.probabilities[answer] if e.probabilities else 1.0) for e in examples]
        own = sorted(p for mine, p in score if mine)
        cut = own[math.floor(limit * (len(own) + 1) / 100) - 1]
        # A lower cutoff keeps the limit too. Go down as far as no example of another answer comes in between.
        below = max((p for mine, p in score if not mine and p < cut), default=-1.0)
        cutoffs[answer] = min(p for p in own if p > below)
    lengths = [e.length for e in examples]
    return {"cutoffs": cutoffs, "length": [min(lengths), max(lengths)]}


def unlike(rule, length):
    """Why a text is not like the examples: less than half as long as the shortest, or more than twice as long as the longest."""
    low, high = rule["length"]
    return "" if low / 2 <= length <= high * 2 else f"the text has {length} characters, the examples had {low} to {high}"


def judge(rule, probabilities, length):
    """The one answer that is still possible. With none or more than one: check, and why."""
    if unlike(rule, length):
        return CHECK, unlike(rule, length)
    if probabilities is None:
        return CHECK, "the model did not answer with a letter"
    possible = [answer for answer, cut in rule["cutoffs"].items() if probabilities[answer] >= cut]
    if len(possible) == 1:
        return possible[0], ""
    if not possible:
        return CHECK, "the model is less sure than it was with the examples"
    return CHECK, " and ".join(f"{answer} ({probabilities[answer]:.2f})" for answer in possible) + " are possible"


def count(rule, examples, answers):
    """For each right answer: how many right, wrong and handed back."""
    counts = {answer: Counter(right=0, wrong=0, check=0) for answer in answers}
    for example in examples:
        verdict = judge(rule, example.probabilities, example.length)[0]
        counts[example.answer][CHECK if verdict == CHECK else "right" if verdict == example.answer else "wrong"] += 1
    return counts


def halves(examples, answers, limit, runs=200):
    """Set the cutoffs on a random part of the examples and count on the others, many times. In 100 texts each.

    For 5 wrong in 100 the part has 19, 39, 59 ... examples, because there the cutoffs use the limit up. With 50
    they would let only 4 in 100 through, and the result would look better than the cutoffs in the file.
    """
    draw, total = random.Random(0), {answer: Counter() for answer in answers}
    for _ in range(runs):
        kept, others = [], []
        for answer in answers:
            own = [e for e in examples if e.answer == answer]
            draw.shuffle(own)
            steps = max(1, math.floor(limit * (len(own) + 1) / 100) // 2)
            part = math.ceil(100 * steps / limit) - 1
            kept, others = kept + own[:part], others + own[part:]
        for answer, counts in count(fit(kept, answers, limit), others, answers).items():
            total[answer].update(counts)
    return {a: {k: round(100 * n / sum(c.values()), 1) for k, n in c.items()} if sum(c.values()) else None
            for a, c in total.items()}


def bad_luck(size, limit):
    """The limit holds on average. In 19 of 20 measurements with `size` examples the share is below this."""
    below, low, high = math.floor(limit * (size + 1) / 100), 0.0, 1.0
    for _ in range(40):
        x = (low + high) / 2
        chance = sum(math.exp(math.lgamma(size + 1) - math.lgamma(i + 1) - math.lgamma(size - i + 1)
                              + i * math.log(x) + (size - i) * math.log1p(-x)) for i in range(below))
        low, high = (x, high) if chance > 0.05 else (low, x)
    return round(100 * high, 1)


# ---- files ---------------------------------------------------------------------------------------

def read(path, name):
    """A message calls the file by this name: a text that was typed by mistake can stand in the place of the path."""
    try:
        if path in (None, "-"):
            if sys.stdin.isatty():
                print("Type the text and end it with Ctrl-D.", file=sys.stderr)
            return sys.stdin.buffer.read().decode("utf-8-sig")
        with open(path, "rb") as file:
            return file.read().decode("utf-8-sig")
    except OSError as error:
        raise Problem(f"Can not read {name}: {error.strerror}") from None
    except UnicodeDecodeError:
        raise Problem(f"{path or 'The text'} is not UTF-8.") from None


def clean(text):
    text = text.replace("\r\n", "\n").strip()
    if not any(sign.isprintable() and not sign.isspace() for sign in text):  # some mails hold only invisible signs
        raise Problem("The text is empty.")
    return text


def read_examples(path, answers):
    """JSON lines or CSV with "text" and "answer". Gives [text, answer] for each line, also when a text comes again."""
    data, names, rows, seen = read(path, "the file with the examples"), {a.casefold(): a for a in answers}, [], {}
    if path.lower().endswith(".csv"):
        csv.field_size_limit(len(data) + 1)
        table = csv.DictReader(io.StringIO(data, newline=""))
        lines = [(table.line_num, row) for row in table]
    else:
        lines = [(number, line) for number, line in enumerate(data.split("\n"), 1) if line.strip()]
    for number, row in lines:
        try:
            row = json.loads(row) if isinstance(row, str) else row
            text, answer = clean(row["text"]), names.get(str(row["answer"]).strip().casefold())
        except (ValueError, KeyError, TypeError, AttributeError, Problem):
            raise Problem(f'Line {number} of the examples does not have a "text" and an "answer".') from None
        if not answer:
            raise Problem(f'Line {number} of the examples: the "answer" must be one of {", ".join(answers)}.')
        first, known = seen.setdefault(" ".join(text.split()), (number, answer))
        if known != answer:
            raise Problem(f"Lines {first} and {number} of the examples have the same text and different answers.")
        rows.append([text, answer])
    return rows


def seal(rule):
    """Changes with every line of the file and with every word that the tool puts around the text."""
    asked = [prompt(CONTROL, rule["question"], order) for order in turns(rule["answers"])]
    lines = {name: value for name, value in rule.items() if name != "seal"}
    return hashlib.sha256(json.dumps([asked, lines], sort_keys=True).encode()).hexdigest()[:16]


def load(path, name="the measurement"):
    """A file from measure, when it is whole and nobody changed it."""
    try:
        rule = json.loads(read(path, name))
        rule["model"], rule["served"], rule["control"], rule["of_100_texts"], rule["examples"], rule["date"]
        whole = (set(rule["cutoffs"]) == set(rule["answers"]) and len(rule["length"]) == 2
                 and all(0 <= cut <= 1 for cut in rule["cutoffs"].values()))
        same = rule["seal"] == seal(rule)
    except (ValueError, KeyError, TypeError, AttributeError):
        whole = same = False
    if not whole:
        raise Problem(f"{path} is not a measurement of Scuba Decide.")
    if not same:
        raise Problem("The file or the words around the text changed after the measurement. Measure again.")
    return rule


# ---- the commands --------------------------------------------------------------------------------

def connect(args, model=None):
    return Server(args.url, args.model or model, os.environ.get("SCUBA_DECIDE_KEY", ""), args.timeout)


def expect(args, rule):
    """Refuse when the command names another model, question or way than the one that was measured."""
    votes = round_up(args.votes, rule["answers"]) if args.votes else None
    for name, now, then in (("model", args.model and last_part(args.model), rule["model"]), ("question", args.question, rule["question"]),
                            ("answers", args.answers, rule["answers"]), ("votes", votes, rule["way"].get("votes", 0))):
        if now and now != then:
            raise Problem(f"The {name} changed: measured with {then!r}, now {now!r}. Measure again.")


def connect_measured(args, rule):
    """The server of a measurement, when the measured model still answers there."""
    server = connect(args, rule["model"])
    server.served = rule["served"]
    if not same_model(rule["control"], control(server, rule["question"], rule["answers"], rule["way"])):
        raise Problem(f"Another model answers under the name {rule['model']}: its reply to the control text is another. Measure again.")
    return server


def ask_once(args, text, question, answers, model=None):
    server = connect(args, model)
    reading = ask(server, text, question, answers, find_way(server, question, answers, args.votes))
    if not reading.probabilities:
        raise Problem(f"No answer: {reading.notes[0]}.")
    return {"answer": NOT_MEASURED, "probabilities": reading.probabilities, "notes": reading.notes}


def decide(args, rule, text):
    reading = Reading(None, False, [], 0)
    if not unlike(rule, len(text)):
        reading = ask(connect_measured(args, rule), text, rule["question"], rule["answers"], rule["way"])
    verdict, why = judge(rule, reading.probabilities, len(text))
    return {"answer": verdict, "why": why, "probabilities": reading.probabilities, "notes": reading.notes}


def read_all(server, rows, question, answers, way):
    """Ask about every text. Gives the examples for the cutoffs, and some numbers about the readings."""
    readings, known = [], {}
    for text, _ in rows:
        if text not in known or "votes" in way:  # votes can come out differently each time, and the cutoffs must see that
            known[text] = ask(server, text, question, answers, way)
        readings.append(known[text])
        if sys.stderr.isatty():
            print(f"\r{len(readings)} of {len(rows)} ", end="" if len(readings) < len(rows) else "\n", file=sys.stderr, flush=True)
    return ([Example(right, r.probabilities, len(text)) for (text, right), r in zip(rows, readings)],
            {"order_changed": sum(r.changed for r in readings), "no_letter": sum(r.probabilities is None for r in readings),
             "seconds": round(statistics.median(r.seconds for r in readings), 2)})


def say(facts, size):
    none = f"{facts['no_letter']} replies had no letter. " if facts["no_letter"] else ""
    print(f"The order of the answers changed {facts['order_changed']} of {size} answers. {none}{facts['seconds']:g} seconds for each text.")


def run_ask(args):
    result = ask_once(args, clean(read(args.text, "the file with the text")), args.question, args.answers)
    if args.json:
        return print(json.dumps(result))
    width = max(map(len, args.answers))
    print("\n".join([NOT_MEASURED] + [f"{a:<{width}}  {p:.3f}" for a, p in result["probabilities"].items()]))
    for note in result["notes"]:
        print(f"note: {note}", file=sys.stderr)


def run_measure(args):
    limit, answers, question = args.limit, args.answers, args.question
    rows = read_examples(args.examples, answers)
    size = Counter(answer for _, answer in rows)
    different = Counter({" ".join(text.split()): answer for text, answer in rows}.values())
    missing = [f"{needed(limit) - different[a]} more for {a}" for a in answers if different[a] < needed(limit)]
    if missing:
        raise Problem(f"Too few examples. {float(limit):g} wrong in 100 needs {needed(limit)} different texts for each answer: "
                      f"{', '.join(missing)}.")
    if os.path.isdir(args.out) or not os.access(os.path.dirname(os.path.abspath(args.out)), os.W_OK):
        raise Problem(f"Can not write {args.out}")  # said before the long part
    server = connect(args)
    way = find_way(server, question, answers, args.votes)
    reply = control(server, question, answers, way)
    examples, facts = read_all(server, rows, question, answers, way)
    rule = {"question": question, "answers": answers, "limit": float(limit), "model": last_part(args.model), "served": server.served,
            **fit(examples, answers, limit), "examples": {a: size[a] for a in answers}, "of_100_texts": halves(examples, answers, limit),
            "one_in_20_above": max(bad_luck(size[a], limit) for a in answers), **facts, "date": time.strftime("%Y-%m-%d"),
            "way": way, "control": reply, "version": __version__}
    rule["seal"] = seal(rule)
    with open(args.out, "w", encoding="utf-8") as file:
        lines = [f"{json.dumps(name)}: {json.dumps(value, ensure_ascii=False)}" for name, value in rule.items()]
        file.write("{\n" + ",\n".join(lines) + "\n}\n")
    if len(answers) == 2:
        one, two = answers
        low, high = sorted((rule["cutoffs"][one], 1 - rule["cutoffs"][two]))
        print(f"Probability of {one}: below {low:.3g} {two}, above {high:.3g} {one}, between them check.")
    else:
        print("An answer is possible from: " + ", ".join(f"{a} {cut:.3g}" for a, cut in rule["cutoffs"].items()))
    print(f"Limit: {float(limit):g} wrong in 100. Tested on random parts of the examples that the cutoffs did not see:")
    for a, r in rule["of_100_texts"].items():
        print(f"  {a}: of 100 texts {r['right']:.0f} right, {r['wrong']:.1f} wrong, {r['check']:.0f} handed back" if r else
              f"  {a}: not tested, {size[a]} examples are only enough for the cutoff")
    print(f"The limit is an average. For each answer, up to 1 measurement in 20 lets more than {rule['one_in_20_above']:.0f} "
          "in 100 through.")
    say(facts, len(rows))


def run_decide(args):
    rule = load(args.measurement)
    expect(args, rule)
    result = decide(args, rule, clean(read(args.text, "the file with the text")))
    print(json.dumps(result) if args.json else result["answer"])
    for line in [] if args.json else [result["why"], *(f"note: {note}" for note in result["notes"])]:
        if line:
            print(line, file=sys.stderr)
    return 3 if result["answer"] == CHECK else 0


def run_test(args):
    rule = load(args.measurement)
    expect(args, rule)
    rows = read_examples(args.examples, rule["answers"])
    if not rows:
        raise Problem(f"{args.examples} has no examples.")
    examples, facts = read_all(connect_measured(args, rule), rows, rule["question"], rule["answers"], rule["way"])
    if args.json:
        for e in examples:
            print(json.dumps({"answer": judge(rule, e.probabilities, e.length)[0], "right": e.answer, "probabilities": e.probabilities}))
        return
    counts = count(rule, examples, rule["answers"])
    for a, c in [*counts.items(), ("all", sum(counts.values(), Counter()))]:
        share = f" Wrong in 100: {100 * c['wrong'] / sum(c.values()):.1f}" if sum(c.values()) else ""
        print(f"{a}: {c['right']} right, {c['wrong']} wrong, {c['check']} handed back.{share}")
    say(facts, len(rows))


# ---- for agents ----------------------------------------------------------------------------------

MEANS_CHECK = ('"check" means that the measured limit on wrong answers allows no answer here. Decide it yourself, ask a bigger model '
               'or ask the person. Never read "check" as yes or no.')
MEANS_NOT_MEASURED = ('"not measured" means that nobody has counted how often this model is wrong on this question. '
                      "The probabilities are a hint and no answer.")


def tools(rules):
    def tool(name, description, /, **fields):
        return {"name": name, "description": description, "inputSchema": {
            "type": "object", "properties": fields, "required": [field for field in fields if field != "answers"]}}
    text = {"type": "string", "description": "The text to judge. It goes to the model that the person chose."}
    listed = [
        tool("list_measured", "The questions that were measured, each with its name, answers, limit and test result."),
        tool("ask", "Ask any question about a text. Gives a probability for each answer. " + MEANS_NOT_MEASURED, text=text,
             question={"type": "string"},
             answers={"type": "array", "items": {"type": "string"}, "description": "The allowed answers. Without them: yes and no."})]
    return listed + [tool("decide", "Answer a measured question about a text. Gives one of its answers or check. " + MEANS_CHECK,
                          name={"type": "string", "enum": sorted(rules)}, text=text)] if rules else listed


def use_tool(args, rules, name, given):
    if name == "list_measured":
        shown = ("question", "answers", "limit", "of_100_texts", "examples", "model", "date")
        return [{"name": name, **{field: rule[field] for field in shown}} for name, rule in rules.items()]
    text, question = str(given.get("text") or ""), str(given.get("question") or "").strip()
    if name == "decide" and given.get("name") in rules:
        rule = rules[given["name"]]  # it names its own model, but of a path only the last part
        model = args.model if last_part(args.model or "") == rule["model"] else None
        return decide(argparse.Namespace(**{**vars(args), "model": model}), rule, clean(text))
    if name == "ask" and question:
        models = {rule["model"] for rule in rules.values()}
        return ask_once(args, clean(text), question, check_answers(given.get("answers") or ["yes", "no"]),
                        models.pop() if len(models) == 1 else None)
    raise Problem(f"Use list_measured, ask with a question, or decide with one of these names: {', '.join(sorted(rules)) or 'none'}.")


def run_mcp(args):
    """JSON-RPC, one message on each line."""
    rules = {os.path.splitext(os.path.basename(path))[0]: load(path, path) for path in args.measurements}
    if len(rules) < len(args.measurements):
        raise Problem("Two measurements have the same name. An agent could not tell them apart.")
    known = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
    for line in sys.stdin:
        try:
            message = json.loads(line)
            number, method, given = message.get("id"), message.get("method"), dict(message.get("params") or {})
        except (ValueError, TypeError, AttributeError):
            print(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "This is no JSON message."}}), flush=True)
            continue
        if number is None or method is None:
            continue  # a notification
        answer = {"jsonrpc": "2.0", "id": number}
        if method == "initialize":
            version = given.get("protocolVersion")
            answer["result"] = {"protocolVersion": version if version in known else known[-1], "capabilities": {"tools": {}},
                                "serverInfo": {"name": "scuba-decide", "version": __version__},
                                "instructions": f"{MEANS_CHECK} {MEANS_NOT_MEASURED} An error is no answer."}
        elif method == "ping":
            answer["result"] = {}
        elif method == "tools/list":
            answer["result"] = {"tools": tools(rules)}
        elif method == "tools/call":
            try:
                said, failed = json.dumps(use_tool(args, rules, given.get("name"), given.get("arguments") or {}), ensure_ascii=False), False
            except Exception as error:  # one bad call does not end the server
                said, failed = f"No answer. {error if isinstance(error, Problem) else 'A bug: ' + type(error).__name__}", True
            answer["result"] = {"content": [{"type": "text", "text": said}], "isError": failed}
        else:
            answer["error"] = {"code": -32601, "message": "Unknown method"}
        print(json.dumps(answer), flush=True)


# ---- the command line ----------------------------------------------------------------------------

def check_answers(answers):
    names = [str(a).strip() for a in answers] if isinstance(answers, list) else []
    if not 2 <= len(names) <= len(LETTERS) or len({n.casefold() for n in names}) < len(names) or not all(names):
        raise Problem(f"Give 2 to {len(LETTERS)} different answers.")
    if {CHECK, NOT_MEASURED} & {n.casefold() for n in names}:
        raise Problem(f'"{CHECK}" and "{NOT_MEASURED}" can not be answers.')
    return names


def check_limit(text):
    try:
        limit = Fraction(text)
    except (ValueError, ZeroDivisionError):
        limit = 0
    if not Fraction(1, 100) <= limit <= 50:
        raise argparse.ArgumentTypeError("must be a number from 0.01 to 50, for example 5 for 5 wrong in 100")
    return limit


class Parser(argparse.ArgumentParser):
    def error(self, message):
        """Without the words that were typed: they can be a text or a key in the wrong place."""
        super().error(re.sub("(unrecognized arguments|ambiguous option|explicit argument|invalid [a-z ]+).*", r"\1", message, flags=re.S))


def arguments(argv):
    parser = Parser(prog="scuba-decide", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="ask|measure|decide|test|mcp")

    def command(run, summary, asks=False, measured=False):
        one = commands.add_parser(run.__name__[4:], help=summary, description=summary)
        one.set_defaults(run=run)
        one.add_argument("--url", default=os.environ.get("SCUBA_DECIDE_URL"), help="your server (or SCUBA_DECIDE_URL)")
        one.add_argument("--model", default=os.environ.get("SCUBA_DECIDE_MODEL"), help="a model on it (or SCUBA_DECIDE_MODEL)")
        one.add_argument("--timeout", type=float, default=120, metavar="SECONDS", help="for each request (default: 120)")
        one.add_argument("--votes", type=int, default=0, metavar="N", help="for a server without logprobs: ask N times and count")
        if asks or measured:
            one.add_argument("-q", "--question", required=asks, help="the question" if asks else "refuse when it is not the measured one")
            one.add_argument("-a", "--answers", metavar="A,B", type=lambda names: names.split(","), default=["yes", "no"] if asks else None,
                             help="the allowed answers (default: yes,no)" if asks else "refuse when they are not the measured ones")
        if measured:
            one.add_argument("measurement", help="a file from measure")
        return one

    text = {"nargs": "?", "help": "a file (default: standard input)"}
    examples = {"help": 'JSON lines or CSV with "text" and "answer"'}
    one = command(run_ask, "One question about one text, not measured.", asks=True)
    one.add_argument("text", **text)
    one.add_argument("--json", action="store_true")
    one = command(run_measure, "Find the cutoffs for a question with your own examples.", asks=True)
    one.add_argument("examples", **examples)
    one.add_argument("--limit", type=check_limit, default=Fraction(5), metavar="N",
                     help="wrong in 100, for each right answer (default: 5)")
    one.add_argument("-o", "--out", required=True, metavar="FILE", help="where the measurement goes")
    one = command(run_decide, "Answer, or check. Exit code 0: an answer. 3: check. 2: an error.", measured=True)
    one.add_argument("text", **text)
    one.add_argument("--json", action="store_true")
    one = command(run_test, "Count right, wrong and handed back on examples that measure has not seen.", measured=True)
    one.add_argument("examples", **examples)
    one.add_argument("--json", action="store_true", help="one line for each text")
    one = command(run_mcp, "Serve list_measured, ask and decide to an agent.")
    one.add_argument("measurements", nargs="*", help="files from measure")
    args = parser.parse_args(argv)
    if getattr(args, "answers", None):
        args.answers = check_answers(args.answers)
    return args


def main(argv=None):
    """Exit codes: 0 done or an answer, 3 check, 2 no answer. Never 1, because a broken Python ends with 1."""
    sys.stderr = sys.stderr or open(os.devnull, "w")  # when it is closed, Python prints messages on standard output
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        args = arguments(argv)
        return args.run(args) or 0
    except Problem as problem:
        print(f"scuba-decide: {problem}", file=sys.stderr)
    except KeyboardInterrupt:
        print("scuba-decide: stopped", file=sys.stderr)
    except Exception as error:  # its message could hold a text, so only the kind and the place
        place = error.__traceback__
        while place.tb_next:
            place = place.tb_next
        print(f"scuba-decide: a bug, {type(error).__name__} in line {place.tb_lineno}. No answer.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
