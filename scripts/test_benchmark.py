#!/usr/bin/env python3
"""Tests for ollama_mac_benchmark.py against a fake Ollama server. Run: python3 scripts/test_benchmark.py"""

import csv
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "ollama_mac_benchmark.py"
sys.path.insert(0, str(SCRIPT.parent))
import ollama_mac_benchmark as bench  # noqa: E402

GRID = [[1, 2, 3], [4, 5, 6]]


def arc(expected, text):
    return bench.evaluate_case({"expected": expected, "scoring": {"type": "arc_json"}}, text)["passed"]


class Grader(unittest.TestCase):
    def test_correct_answers_pass(self):
        self.assertTrue(arc([GRID], json.dumps([GRID])))
        self.assertTrue(arc([GRID], json.dumps(GRID)), "a bare grid is a one-grid answer")
        self.assertTrue(arc([GRID], "```json\n" + json.dumps([GRID], indent=2) + "\n```"))
        self.assertTrue(arc([GRID, GRID], json.dumps([GRID, GRID])))
        self.assertTrue(arc([GRID], "First [[9]] then the answer: " + json.dumps([GRID])))

    def test_wrong_answers_fail(self):
        self.assertFalse(arc([GRID], json.dumps([[[1, 2, 3], [4, 5, 7]]])))
        self.assertFalse(arc([GRID], json.dumps(GRID[-1])), "the last row alone is not the answer")
        self.assertFalse(arc([GRID, GRID], json.dumps([GRID])))
        self.assertFalse(arc([GRID], "[[1,2,3],[4,5,"))
        self.assertFalse(arc([GRID], ""))
        self.assertFalse(arc([[[1]]], "[[true]]"))


class Helpers(unittest.TestCase):
    def test_parse_host(self):
        for value in ("127.0.0.1:11434", "http://127.0.0.1:11434", "127.0.0.1"):
            self.assertEqual(bench.parse_host(value), ("127.0.0.1", 11434))
        self.assertEqual(bench.parse_host("studio:9000"), ("studio", 9000))

    def test_redact(self):
        text = "  Chip: Apple M4\n  Serial Number (system): ABC\n  Hardware UUID: X\n  Memory: 32 GB"
        self.assertEqual(bench.redact(text), "  Chip: Apple M4\n  Memory: 32 GB")


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["model"] == "missing":
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        if self.path == "/api/show":
            self.wfile.write(b"{}")
            return
        self.server.requests.append(body)
        prompt = body["prompt"]
        if "crash" in prompt:
            self.say(error="model runner has unexpectedly stopped")
            return
        self.say(thinking="[[0]] is a decoy. ")
        if "forever" in prompt:
            try:
                while True:
                    self.say(response="x")
                    time.sleep(0.02)
            except OSError:
                self.server.hung_up.set()
            return
        self.say(response=json.dumps([GRID])[:9])
        self.say(response=json.dumps([GRID])[9:])
        self.say(done=True, done_reason="length" if "capped" in prompt else "stop", load_duration=5 * 10**8,
                 prompt_eval_count=100, prompt_eval_duration=10**9, eval_count=50, eval_duration=2 * 10**9)

    def say(self, **chunk):
        self.wfile.write(json.dumps(chunk).encode() + b"\n")
        self.wfile.flush()


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        self.server.daemon_threads = True
        self.server.requests, self.server.hung_up = [], threading.Event()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def start(self, prompts, *extra, model="fake"):
        suite = self.root / "suite.jsonl"
        cases = [{"id": p, "prompt": p, "expected": [GRID], "scoring": {"type": "arc_json"}, "benchmark": "t"} for p in prompts]
        suite.write_text("\n".join(map(json.dumps, cases)))
        # Stub the Mac and Ollama commands so the test touches nothing real.
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        for name in ("ollama", "caffeinate"):
            stub = bin_dir / name
            stub.write_text(f'#!/bin/sh\necho "{name} $@" >> "{self.root}/calls"\n')
            stub.chmod(0o755)
        return subprocess.Popen(
            [sys.executable, str(SCRIPT), "--model", model, "--suite", str(suite), "--output-root", str(self.root / "runs"),
             "--models-root", str(self.root / "models"), "--pause-seconds", "0", "--max-loops", "1",
             "--host", f"127.0.0.1:{self.server.server_port}", *extra],
            env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def rows(self, name):
        with next((self.root / "runs").glob(f"*/{name}.csv")).open() as handle:
            return list(csv.DictReader(handle))

    def test_full_loop(self):
        proc = self.start(["good", "capped", "crash"], "--num-ctx", "2048", "--num-predict", "99")
        _, err = proc.communicate(timeout=30)
        self.assertEqual(proc.returncode, 0, err)
        warmup, good, capped, crash = self.rows("interactions")
        self.assertEqual((good["passed"], good["done_reason"], good["error"]), ("True", "stop", ""))
        self.assertEqual((good["prompt_tokens"], good["output_tokens"], good["output_tokens_per_second"]), ("100", "50", "25.0"))
        self.assertEqual(good["load_seconds"], "0.5")
        self.assertEqual(capped["done_reason"], "length")
        self.assertEqual((crash["scored"], crash["error"]), ("False", "model runner has unexpectedly stopped"))
        summary, = self.rows("benchmark_summary")
        self.assertEqual([summary[k] for k in ("runs", "scored_runs", "passed_runs", "errors", "hit_output_limit")], list("32211"))
        self.assertEqual({json.dumps(r["options"], sort_keys=True) for r in self.server.requests},
                         {'{"num_ctx": 2048, "num_predict": 99}'})
        self.assertIn(f"caffeinate -i -w {proc.pid}", (self.root / "calls").read_text())

    def test_ctrl_c_stops_generation_and_keeps_the_log(self):
        proc = self.start(["good", "forever", "never reached"])
        deadline = time.time() + 20
        while len(self.server.requests) < 3 and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(0.2)
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=20)
        self.assertEqual(proc.returncode, 130, err)
        self.assertTrue(self.server.hung_up.wait(5), "Ollama must see the disconnect")
        rows = self.rows("interactions")
        self.assertEqual([r["case_id"] for r in rows], ["__warmup__", "good", "forever"])
        self.assertEqual((rows[-1]["error"], rows[-1]["scored"]), ("interrupted", "False"))
        self.assertEqual(self.rows("loops")[0]["pass_rate"], "1.0")

    def test_missing_model_fails_fast(self):
        _, err = (proc := self.start(["good"], model="missing")).communicate(timeout=30)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ollama pull missing", err)


if __name__ == "__main__":
    unittest.main()
