# Community provider directory

| Manifest | Protocol | Validation |
| --- | --- | --- |
| [Loopback example](loopback/provider.toml) | OpenAI Chat | Offline configuration check in CI. Sample prices only. |

Run `connectllm provider check providers/loopback` from the repository root. This directory is for reviewable examples. Nothing here loads automatically.

For a contribution, add a directory with a provider.toml, maintainer, supported model IDs, pricing source and date, tested capabilities, known translation losses and a link to reproducible tests. Use environment variable names for credentials. Include no credentials, real customer prompts or production responses. Mark unverified operations explicitly. See the [adapter guide](../docs/provider-development.md).
