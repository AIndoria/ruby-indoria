"""Read one synthetic report, issue four private assignments, collect answers."""
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

def run():
    key = Path(os.environ["RUBY_KEY_FILE"]).read_text().strip()
    port = int(os.getenv("RUBY_PORT", "8080"))
    base = f"http://127.0.0.1:{port}/experimental/workers/"
    pending = []

    def post(action, **data):
        req = Request(base + action, json.dumps(data).encode(),
                      {"Content-Type": "application/json", "X-API-Key": key})
        with urlopen(req, timeout=30) as response:
            return json.load(response)

    def submit(action, **data):
        ticket = post(action, **data)
        if "handle" not in ticket:
            raise RuntimeError(f"{action} was not accepted: {ticket}")
        pending.append(ticket)
        return ticket

    def collect(ticket):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            answer = post("collect", **ticket)
            if answer["revision"] != ticket["revision"]:
                raise RuntimeError("unexpected revision")
            if answer["status"] != "pending":
                return answer
            time.sleep(0.1)
        raise TimeoutError("worker did not finish")

    codes = ["FALCON", "TIGER", "ORANGE", "COPPER"]
    report = "Operations report. Use the exact code words.\n" + "\n".join(
        f"Station {i//31} has code word {codes[i//31]}."
        if i % 31 == 0 and i < 124 else f"Row {i:03d}: stable." for i in range(143))
    try:
        root = submit("prepare", evidence=report)
        prepared = collect(root)
        print("Prepared", prepared["prompt_tokens"], "tokens")
        jobs = [submit("fork", **root, max_tokens=768,
                       task=f"What is the code word for station {i}? Reply with the single code word.")
                for i in range(len(codes))]
        for i, ticket in enumerate(jobs):
            answer = collect(ticket)
            print(i, answer["content"], "expected", codes[i], "shared pages",
                  answer["shared_pages"], "tokens reused", answer["reused_tokens"])
    finally:
        for ticket in reversed(pending):
            try:
                post("retire", **ticket)
            except OSError as exc:
                print("Retirement failed for revision", ticket["revision"], exc)

if __name__ == "__main__":
    run()
