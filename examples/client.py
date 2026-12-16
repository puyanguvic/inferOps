"""Run on a different computer: pip install openai."""
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("INFEROPS_BASE_URL", "http://127.0.0.1:18000/v1"),
    api_key=os.environ["INFEROPS_API_KEY"],
)
response = client.chat.completions.create(
    model=os.environ.get("INFEROPS_MODEL", "qwen4"),
    messages=[{"role": "user", "content": "Explain the Transformer in one paragraph."}],
    max_tokens=512,
)
print(response.choices[0].message.content)
