"""Verify the discovery-tree collector through a local OpenAI-compatible provider."""

import json
import os
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest


@pytest.fixture
def scripted_provider():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            prompt = next(message["content"] for message in reversed(payload["messages"]) if message["role"] == "user")
            requests.append((prompt, payload))
            if len(requests) == 4:
                self._reply(400, {"error": {"message": "private-provider-error", "type": "invalid_request_error"}})
                return
            match = re.search(r"\((-?\d+)\) \* \((-?\d+)\) \+ \((-?\d+)\)", prompt)
            if match:
                left, right, offset = map(int, match.groups())
                answer = str(left * right + offset + (len(requests) == 2))
            else:
                answer = "ordinary Hermes response"
            choice = {"index": 0, "finish_reason": "stop"}
            chunk = {"id": "benchmark-1", "created": 1, "model": payload["model"], "choices": [choice],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
            message = {"role": "assistant", "content": answer}
            if payload.get("stream"):
                choice["delta"] = message
                chunk["object"] = "chat.completion.chunk"
                body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
                self._send(200, "text/event-stream", body)
            else:
                choice["message"] = message
                chunk["object"] = "chat.completion"
                self._reply(200, chunk)

        def _reply(self, status, payload):
            self._send(status, "application/json", json.dumps(payload).encode())

        def _send(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


def test_collect_records_verified_attempts_and_links(tmp_path, scripted_provider):
    from hermes_constants import get_hermes_home

    base_url, requests = scripted_provider
    home = get_hermes_home()
    (home / "config.yaml").write_text(
        f'model:\n  provider: custom\n  default: benchmark-model\n  base_url: "{base_url}"\n', encoding="utf-8",
    )
    output = tmp_path / "trees.json"
    command = [sys.executable, "-m", "evals.dream_rsi", "collect", "--seed", "5", "--output", str(output)]
    process = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert process.returncode == 0, process.stdout + process.stderr
    original = output.read_text(encoding="utf-8")
    record = json.loads(original)
    assert set(record) == {"schema_version", "run_id", "seed", "requested_tasks", "trees"}
    assert record["schema_version"] == 1
    assert record["seed"] == 5
    tree, = record["trees"]
    assert set(tree) == {"task_id", "verifier_version", "attempts"}
    assert tree["verifier_version"] == "exact-integer-v1"
    first, second, first_refinement, second_refinement = tree["attempts"]
    assert [row["kind"] for row in tree["attempts"]] == ["start", "start", "refine", "refine"]
    assert [row["outcome"] for row in tree["attempts"]] == ["pass", "fail", "pass", "unknown"]
    assert [row["parent_id"] for row in tree["attempts"]] == [None, None, first["attempt_id"], second["attempt_id"]]
    assert len({row["attempt_id"] for row in tree["attempts"]}) == 4
    assert [row["refinable"] for row in tree["attempts"]] == [True, True, None, None]
    for row in tree["attempts"]:
        assert set(row) == {"attempt_id", "parent_id", "kind", "outcome", "elapsed_ms", "api_calls", "total_tokens", "refinable"}
        assert row["elapsed_ms"] >= 0
    assert first_refinement["total_tokens"] == 15
    assert first_refinement["api_calls"] == 1
    assert second_refinement["total_tokens"] is None
    assert "private-provider-error" not in original
    assert all(payload["model"] == "benchmark-model" and not payload.get("tools") for _, payload in requests)
    assert len(requests) == 4
    assert requests[0][0] == requests[1][0]
    assert all("previous attempt's answer" in prompt for prompt, _ in requests[2:])
    assert not any(path.is_file() for path in (home / "sessions").rglob("*"))

    repeated = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    assert repeated.returncode != 0
    assert output.read_text(encoding="utf-8") == original
    assert len(requests) == 4

    ordinary = subprocess.run(
        [sys.executable, "-c", "from contextlib import closing\nfrom run_agent import AIAgent\n"
         "import sys\nwith closing(AIAgent(provider='custom', model='benchmark-model', api_key='dummy', "
         "base_url=sys.argv[1], enabled_toolsets=[], quiet_mode=True, skip_background_review=True, "
         "skip_memory=True)) as agent:\n"
         "    assert agent.run_conversation('Ordinary test prompt')['completed']\n", base_url],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert ordinary.returncode == 0, ordinary.stdout + ordinary.stderr
    assert [path.name for path in tmp_path.glob("*.json")] == ["trees.json"]


def test_unusable_starts_are_scored_and_have_no_refinements(tmp_path):
    from evals.dream_rsi.__main__ import _collect

    replies = iter([
        {"completed": True, "final_response": "The answer is 42."},
        {"completed": True, "interrupted": True, "final_response": "42"},
    ])
    output = tmp_path / "trees.json"
    _collect(lambda _: next(replies), 7, 1, output)
    attempts = json.loads(output.read_text(encoding="utf-8"))["trees"][0]["attempts"]
    assert [(row["kind"], row["outcome"]) for row in attempts] == [("start", "fail"), ("start", "unknown")]
    assert [row["refinable"] for row in attempts] == [False, False]
