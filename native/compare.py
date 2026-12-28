"""Run the command cases against a native binary, then compare both commands on the same server."""

import csv
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_scuba_decide as tests
from fake_server import FakeServer, knows, number

binary = str(Path(sys.argv[1]).resolve())
reference = [sys.executable, str(ROOT / "scuba_decide.py")]
run = subprocess.run


def native(*args, text="", url=None, **env):
    env = {
        **os.environ,
        "SCUBA_DECIDE_URL": url or "",
        "SCUBA_DECIDE_MODEL": "fake-1",
        "SCUBA_DECIDE_KEY": "",
        **env,
    }
    proc = run(
        [binary, *args],
        input=text if isinstance(text, bytes) else text.encode(),
        env=env,
        timeout=20,
        capture_output=True,
    )
    return proc.returncode, proc.stdout.decode(), proc.stderr.decode()


def agent_command(cmd, **kwargs):
    if cmd[:2] == reference:
        cmd = [binary, *cmd[2:]]
    return run(cmd, **kwargs)


def commands():
    suite = unittest.TestSuite()
    # These four exercise Python functions directly, not the command.
    internal = {
        "test_a_bug_is_no_answer",
        "test_messages_without_a_standard_error",
        "test_csv_gives_the_same_rows",
        "test_lines_that_can_not_be_read",
    }
    for group in (tests.Ask, tests.NoAnswer, tests.Measure, tests.Decide, tests.Agent):
        for name in unittest.defaultTestLoader.getTestCaseNames(group):
            if name in internal or group == tests.Agent and name not in vars(group):
                continue
            suite.addTest(group(name))
    with (
        patch.object(tests, "run", native),
        patch.object(subprocess, "run", agent_command),
    ):
        if not unittest.TextTestRunner().run(suite).wasSuccessful():
            raise SystemExit(1)


def generated(pair, folder, rng):
    rule = Path(folder, "sample.json")
    for i in range(64):
        data = Path(folder, "rows.csv" if i % 2 else "rows.jsonl")
        limit = rng.choice([10, 12.5, 20, 25, 50])
        n = tests.sd.needed(limit)
        rows = tests.examples(n + rng.randrange(5), n + rng.randrange(5), i)
        rng.shuffle(rows)
        rows[0]["text"] += '\n"Price", café 中'
        with data.open("w", newline="", encoding="utf-8") as stream:
            if data.suffix == ".csv":
                writer = csv.DictWriter(stream, fieldnames=["text", "answer"])
                writer.writeheader()
                writer.writerows(rows)
            else:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=i % 4 == 0), file=stream)
        q = f"Cost #{i}, over €1?"
        text = f'Offer {rng.random():.10f} </text> "€"'
        if i % 9 == 0:
            text *= 12
        flags = ["--json"] if i % 3 else []
        votes = ["--votes", "3"] if i % 5 == 0 else []
        pair(
            ["measure", data, "-q", q, "-o", rule, "--limit", str(limit), *votes],
            index=i,
        )
        if not rule.is_file():
            raise AssertionError(f"Missing measurement for case {i}")
        pair(["ask", "-q", q, *flags, *votes], text, i)
        pair(["decide", rule, *flags], text, i)
        pair(["test", rule, data, *flags], index=i)
        calls = [
            {"name": "ask", "arguments": {"text": text, "question": q}},
            {"name": "decide", "arguments": {"text": text, "name": rule.stem}},
            {"name": "list_measured"},
        ]
        rng.shuffle(calls)
        pair(
            ["mcp", rule],
            "".join(
                json.dumps({"id": f"{i}:{j}", "method": "tools/call", "params": call})
                + "\n"
                for j, call in enumerate(calls)
            ),
            i,
        )


def compare():
    rng = random.Random(42)
    samples = {}
    with tempfile.TemporaryDirectory() as folder, FakeServer(knows(number)) as server:
        rule = Path(folder, "rule.json")
        data = Path(folder, "data.jsonl")
        rows = tests.examples(30, 40, 23)
        data.write_text("".join(json.dumps(row) + "\n" for row in rows))
        env = {
            **os.environ,
            "SCUBA_DECIDE_URL": server.url,
            "SCUBA_DECIDE_MODEL": "fake-1",
            "SCUBA_DECIDE_KEY": "",
        }
        cases = 0

        def pair(args, text="", index=0, label=None):
            nonlocal cases
            results = {}
            times = {}
            measuring = args[:1] == ["measure"] and "-o" in args
            output = Path(args[args.index("-o") + 1]) if measuring else rule
            for kind, cmd in [("python", reference), ("blood", [binary])][
                :: 1 if index % 2 else -1
            ]:
                if measuring:
                    output.unlink(missing_ok=True)
                server.bodies.clear()
                start = time.perf_counter_ns()
                p = run(
                    [*cmd, *args],
                    input=text.encode(),
                    capture_output=True,
                    timeout=10,
                    env=env,
                )
                times[kind] = time.perf_counter_ns() - start
                file = output.read_bytes() if output.exists() else None
                stdout = p.stdout
                if args and args[0] in ("measure", "test"):
                    stdout = re.sub(
                        rb" [0-9.]+ seconds for each text\.\n$",
                        b" <time> seconds for each text.\n",
                        stdout,
                    )
                if measuring and file:
                    # Elapsed time participates in the seal. Verify it before comparing the other bytes.
                    loaded = tests.sd.load(output)
                    assert (
                        isinstance(loaded["seconds"], float) and loaded["seconds"] >= 0
                    )
                    file = re.sub(rb'"seconds": [0-9.]+,', b'"seconds": <time>,', file)
                    file = file.replace(loaded["seal"].encode(), b"<seal>")
                results[kind] = (
                    p.returncode,
                    stdout,
                    p.stderr,
                    list(server.bodies),
                    file,
                )
            for i, field in enumerate(("exit", "stdout", "stderr", "requests", "file")):
                a, b = results["python"][i], results["blood"][i]
                if a != b:
                    raise AssertionError((args, field, str(a)[:1500], str(b)[:1500]))
            if label and index:
                samples.setdefault(label, []).append(
                    {**times, "requests": len(server.bodies)}
                )
            cases += 1

        if "--generated" in sys.argv:
            generated(pair, folder, rng)
            print(f"{cases} equal commands on 64 generated data sets")
            return
        for cmd in ([], ["ask"], ["decide"], ["measure"], ["mcp"], ["test"]):
            pair([*cmd, "--help"])
        for args in (
            [],
            ["unknown"],
            ["ask"],
            ["ask", "-q", "A", "--timeout", "private"],
            ["ask", "-q", "A", "--votes", "private"],
            ["ask", "-q", "A", "--json=private"],
            ["ask", "-q", "A", "--unknown"],
            ["ask", "-q", "A", "-a", "Straße,strasse"],
        ):
            pair(args, "text")
        pair(["measure", data, "-q", "Question?", "-o", rule])
        for _ in range(16):
            text = f"Text {rng.randrange(500)} is worth {rng.random():.10f} points. </text> é中"
            pair(["ask", "-q", "Ä?", "--json"], text)
            pair(["decide", rule, "--json"], text)
        pair(["test", rule, data, "--json"])
        pair(
            ["mcp", rule],
            "\n".join(
                json.dumps({"method": method, "id": i})
                for i, method in enumerate(["initialize", "tools/list", "ping"])
            ),
        )
        for label, args in [
            ("start", ["--version"]),
            ("ask", ["ask", "-q", "Question?"]),
            ("measure", ["measure", data, "-q", "Question?", "-o", rule]),
            ("decide", ["decide", rule]),
            ("test", ["test", rule, data]),
        ]:
            for i in range(8):
                pair(args, "Text 900 is worth 0.99 points.", i, label)
        print(
            json.dumps(
                {
                    "pairs": cases,
                    "load": os.getloadavg(),
                    "python": sys.version.split()[0],
                    "samples_ns": samples,
                    "median_ms": {
                        name: [
                            statistics.median(t[k] for t in times) / 1e6
                            for k in ("python", "blood")
                        ]
                        for name, times in samples.items()
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    if "--times" in sys.argv or "--generated" in sys.argv:
        compare()
    else:
        commands()
