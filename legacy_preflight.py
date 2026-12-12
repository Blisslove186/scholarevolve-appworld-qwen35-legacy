"""Verify the AppWorld request and scoring path with scripted model replies on CPU."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
from uuid import uuid4


MARKER = "legacy-preflight-environment-output"
FIRST_STEP = "Inspect the environment.\n\n```python\nprint('" + MARKER + "')\n```"
LAST_STEP = "Finish the protocol probe.\n\n```python\napis.supervisor.complete_task(status='fail')\n```"


def run_preflight(campaign):
    class MockModel(BaseHTTPRequestHandler):
        def send_document(self, status, document):
            body = json.dumps(document).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            """The existing Dev trace records all relevant mock HTTP events."""

        def do_GET(self):
            if self.path != "/v1/models":
                self.send_error(404)
                return
            self.send_document(200, {"data": [{"id": campaign.model}]})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            latest = payload["messages"][-1]["content"]
            if latest.startswith("Environment output:"):
                if MARKER not in latest:
                    self.send_document(400, {"error": {"message": "Missing executed observation in history"}})
                    return
                reply = LAST_STEP
            else:
                reply = FIRST_STEP
            self.send_document(200, {
                "id": "legacy-cpu-mock",
                "created": 1,
                "model": campaign.model,
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": reply}}],
                "usage": {"completion_tokens": 5, "prompt_tokens": 10, "total_tokens": 15},
            })

    run = campaign.run / "preflight" / uuid4().hex[:12]
    with ThreadingHTTPServer(("127.0.0.1", 0), MockModel) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            checks = campaign.probe(server.server_port, run, "cpu-mock", campaign.dev_tasks(), 2)
        finally:
            server.shutdown()
            thread.join()
    if any(result["executed_model_steps"] != 2 or result["http_requests"] != 2
           or not result["finished"] for result in checks.values()):
        raise ValueError(f"The mocked two-step AppWorld protocol did not complete as expected: {run}")
    receipt = {"gpu_requested": False, "real_model_calls": 0, "appworld": campaign.packages["appworld"],
               "checks": checks}
    campaign.baseline.write_json(campaign.run / "cpu-preflight.json", receipt)
    print(json.dumps(receipt), flush=True)
