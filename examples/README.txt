Use Qwen with the OpenAI API

Extract the folder and open a terminal inside it. Both examples use the
URL and model from endpoint.json and verify the server with server.crt.
Get the LAN API key from the server owner. Keep it private.

To call the Responses API with the OpenAI Python SDK, run

    python -m pip install openai httpx
    python client.py "What is the capital of France?"

To use Chat Completions with Python 3 and no extra packages, run

    python ask.py "What is the capital of France?"

Use py on Windows or python3 on macOS and Linux if needed. Enter the LAN
key at the hidden prompt. These examples also accept OPENAI_API_KEY when
OPENAI_BASE_URL matches the URL in endpoint.json. INFEROPS_API_KEY still
works for older setups.

For your own app, use these settings in a dedicated shell. In Bash, run

    export OPENAI_BASE_URL="$(python3 -c 'import json; print(json.load(open("endpoint.json"))["base_url"])')"
    export SSL_CERT_FILE="$PWD/server.crt"
    read -rsp 'LAN API key: ' OPENAI_API_KEY; echo
    export OPENAI_API_KEY

Then you can use the standard Python SDK. Replace qwen4 if endpoint.json
specifies another model.

    from openai import OpenAI

    client = OpenAI()
    response = client.responses.create(model="qwen4", input="Hello!", store=False)
    print(response.output_text)

The gateway supports GET /v1/models, POST /v1/responses,
POST /v1/chat/completions and POST /v1/completions. For streaming,
pass stream=True. Use a Bearer token for HTTP requests.

If a connection times out, check that both computers are on the same
subnet and Wi-Fi allows devices to communicate. HTTP 401 means the LAN key
is missing or incorrect. If the IP address or certificate changes, get a
fresh client folder from the server owner.
