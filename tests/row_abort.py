"""Issue #57. Disconnect mid-prefill, verify slot release and a new reply."""
import http.client
import json
import sys
import time


def check(port):
    def call(path, payload=None, timeout=10):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            conn.request("POST" if payload else "GET", path,
                         json.dumps(payload) if payload else None, {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError((response.status, data[:300]))
            return json.loads(data)
        finally:
            conn.close()

    def prompt(text, stream):
        return dict(model="qwen4-35b-a3b", messages=[dict(role="user", content=text)],
                    max_tokens=4, temperature=0.2, stream=stream)

    route = "/v1/chat/completions"
    para = "long text used to occupy context and test GPU release after client abort"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        body = prompt("Reply with only OK.\n\n" + para * 9000, True)
        conn.request("POST", route, json.dumps(body), {"Content-Type": "application/json"})
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            active = [s for s in call("/slots") if s["is_processing"]
                      and 100 < s["n_prompt_tokens_processed"] < s["n_prompt_tokens"]]
            if active:
                print("Disconnecting at", active[0]["n_prompt_tokens_processed"], "tokens", flush=True)
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("No active long prefill observed")
    finally:
        conn.close()
    start = time.monotonic()
    while any(s["is_processing"] for s in call("/slots")):
        if time.monotonic() - start > 20:
            raise RuntimeError("Slot still busy after 20 seconds")
        time.sleep(0.1)
    print("Idle after", round(time.monotonic() - start, 2), "seconds", flush=True)
    result = call(route, prompt("Say OK.", False), timeout=50)
    if not result.get("choices") or result["usage"]["completion_tokens"] <= 0:
        raise RuntimeError("No follow-up generation")
    print("PASS follow-up generated tokens", flush=True)


if __name__ == "__main__":
    check(int(sys.argv[1]))
