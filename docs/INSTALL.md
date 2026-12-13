# Install Hillclimb

Hillclimb uses Python 3.11 or later. Release wheels include the native daemon for macOS ARM64 and glibc 2.28 or later on Linux x86-64 and ARM64. Use a supported Python security release and a current version of `uv`.

## CLI

```sh
uv tool install --no-build 'synth-hillclimb==0.3.1'
hillclimb --version
hillclimb algorithms --json
```

For the MCP server, TUI, callback server, and project integrations, install the `all` extra.

```sh
uv tool install --no-build 'synth-hillclimb[all]==0.3.1'
hillclimb mcp --help
```

## Python SDK

```sh
uv add 'synth-hillclimb==0.3.1'
```

Use `import hillclimb` in your Python project. Follow the [SDK guide](../SDK.md) to configure and launch a run.

## Verified wheels

Download the wheel for your platform from the [official releases](https://github.com/synth-laboratories/hillclimb/releases). Compare its digest and attestation with the published release set before offline installation. [Release set format](RELEASE-SET.md)
