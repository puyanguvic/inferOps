"""OpenAI Responses example. Install with python -m pip install openai httpx."""
import sys

import httpx
from openai import OpenAI

from ask import api_key, settings, tls_context

endpoint = settings()
prompt = " ".join(sys.argv[1:]) or "Explain the Transformer in one paragraph."

with OpenAI(
    base_url=endpoint["base_url"],
    api_key=api_key(endpoint),
    http_client=httpx.Client(verify=tls_context(), trust_env=False, timeout=300),
) as client:
    response = client.responses.create(
        model=endpoint["model"],
        input=prompt,
        store=False,
    )
    print(response.output_text)
