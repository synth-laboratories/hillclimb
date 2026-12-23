# Hillclimb

Hillclimb optimizes prompts, context, skills, and agent harnesses. It provides a Python SDK, a CLI, and a native campaign daemon. GEPA is the supported default. AR-single and AR-swarm run on Temper and require explicit experimental opt-in.

## Install

```sh
uv tool install --no-build 'synth-hillclimb[all]==0.3.2'
hillclimb --version
hillclimb algorithms --json
```

Use `synth-hillclimb` on PyPI and `import hillclimb` in Python. The wheel includes the daemon. The `all` extra adds MCP, the TUI, the local callback server, and project integrations. [Installation](docs/INSTALL.md)

## Workflows

- Launch and inspect a run from the terminal, then reconnect by its public run ID to review the results. [CLI guide](CLI.md)
- Add Hillclimb to a Python research workflow with `RunRequest`, local evaluation callbacks, and durable run IDs. [SDK guide](SDK.md)
- Expose launch, comparison, and research-log evidence to an MCP client. [MCP guide](MCP.md)

See the [changelog](CHANGELOG.md) for release changes. Hillclimb is released under the Apache 2.0 license.
