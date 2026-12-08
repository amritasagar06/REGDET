"""Make ONE tiny API call and print the full rate-limit message / headers.

  python scripts/check_rate_limit.py
"""
import os

import openai

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

key = os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY")
if not key:
    raise SystemExit("No API key in environment/.env")
base = os.environ.get("REGDET_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.groq.com/openai/v1"
model = os.environ.get("REGDET_MODEL", "openai/gpt-oss-20b")
client = openai.OpenAI(api_key=key, base_url=base, max_retries=0)


def show(headers):
    for k in sorted(headers.keys()):
        if k.lower().startswith(("x-ratelimit", "retry-after")):
            print(f"  {k}: {headers[k]}")


try:
    raw = client.chat.completions.with_raw_response.create(
        model=model, max_tokens=16, messages=[{"role": "user", "content": "Reply with: ok"}])
    print(f"Call succeeded for {model}. Current limits:")
    show(raw.headers)
except openai.RateLimitError as e:
    print("RATE LIMITED. Full message:\n")
    print(e.message if hasattr(e, "message") else str(e))
    print("\nHeaders:")
    show(e.response.headers)
except Exception as e:  # noqa: BLE001
    print(f"{type(e).__name__}: {e}")