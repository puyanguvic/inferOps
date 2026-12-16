# Security

## Reporting vulnerabilities

Please report suspected vulnerabilities privately. Use the repository's
[Security tab](https://github.com/puyanguvic/inferOps/security) if private
vulnerability reporting is available; otherwise request a private contact
channel through the repository without posting sensitive details.

Include the affected version, environment, reproduction steps and potential
impact. Remove credentials, prompts and other private data before reporting.

## Deployment trust boundary

InferOps runs vLLM under an unprivileged local user. It is intended for
trusted infrastructure, not as a hardened public multi-tenant gateway.

- The HTTP API binds to loopback by default. Use SSH, a private VPN or an
  authenticated HTTPS gateway with network access controls for remote clients.
- vLLM's API key does not protect every HTTP route. Do not expose its raw
  service to the public internet.
- API credentials are generated locally and stored in an owner-only file.
  Never commit the file or share the key in issue reports.
- Some model profiles require Hugging Face remote code execution. Review
  the model code and pin a trusted revision for sensitive deployments.
- Keep NVIDIA drivers, Python dependencies and the inference engine updated;
  use reviewed, compatible runtime builds.

For network configuration, see the [deployment guide](docs/deployment.md).
For engine-specific risks, consult [vLLM security guidance](https://docs.vllm.ai/en/stable/usage/security/).
