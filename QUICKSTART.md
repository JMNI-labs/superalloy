# Superalloy Quickstart

Run a pre-compiled `ingot` on Apple silicon with zero Python at serving time.

## Requirements

- **Apple silicon Mac** (M4/M5 MacBook Pro or Mac Studio M5 Ultra; 16 KiB pages).
- **macOS 27.2+** (Metal 4 / `MTLLanguageVersion4_1`).
- **Apple Command Line Tools** (`xcode-select --install`). Full Xcode is not required.
- **Rust toolchain** (edition 2024; `rustc >= 1.85`).
- Optional (only for exporting your own ingots or running qualification scripts):
  Python 3.12+, `uv`, and `maturin`.

## 1. Clone the three repositories

Dependencies flow strictly one way: `grain` ← `superalloy` ← `alloys`.

```sh
mkdir -p ~/Code/superalloy-inference && cd ~/Code/superalloy-inference
git clone https://github.com/JMNI-labs/grain.git
git clone https://github.com/JMNI-labs/superalloy.git
git clone https://github.com/JMNI-labs/alloys.git
```

## 2. Build `superalloy` CLI

```sh
cd ~/Code/superalloy-inference/superalloy
RUSTFLAGS="-D warnings" cargo build --locked --release --manifest-path superalloy-cli/Cargo.toml --bin superalloy
```

Verify the binary has zero `libpython` linkage:

```sh
otool -L superalloy-cli/target/release/superalloy | grep -i python && exit 1 || echo "OK: zero libpython"
```

Optionally install it on your `PATH`:

```sh
mkdir -p ~/.local/bin
ln -sf "$PWD/superalloy-cli/target/release/superalloy" ~/.local/bin/superalloy
```

## 3. Check hardware and OS readiness

```sh
superalloy doctor
```

Confirm `ready: true`, 16 KiB page size, Metal 4 support, and macOS `27.2+`.
If `quench` fails to build, run `xcode-select --install` and verify
`xcrun --show-sdk-version` reports `27.0` or newer.

## 4. Configure trusted publishers

Superalloy verifies signed `ingot` artifacts against `~/.config/superalloy/publisher.json`.
Inspect current entries or add a trusted publisher key before serving:

```sh
superalloy trust list
# Example: add a publisher Ed25519 public key (hex or PEM)
superalloy trust add --name "Local Publisher" --namespace my-org --pubkey <HEX_OR_PEM>
```

## 5. Download an ingot

Download a prepared ingot directory (or `.safetensors` ingot) using the
Hugging Face CLI:

```sh
mkdir -p ~/.cache/superalloy/ingots
hf download <OWNER>/<INGOT_REPO> --local-dir ~/.cache/superalloy/ingots/MODEL_INGOT
```

You can also inspect metadata and signature status before launching:

```sh
superalloy inspect ~/.cache/superalloy/ingots/MODEL_INGOT
```

## 6. Run the server

```sh
superalloy run ~/.cache/superalloy/ingots/MODEL_INGOT --memory-limit -10G
```

By default, `superalloy run` binds `http://127.0.0.1:8000` and serves OpenAI-
and Anthropic-compatible HTTP/SSE APIs plus Prometheus metrics at `/metrics`.

## 7. Optional: install `superalloy-ctl`

For single-host model switching, logs, and a terminal dashboard:

```sh
mkdir -p ~/.config/superalloy ~/.local/bin
cp control/config/inventory.example.toml ~/.config/superalloy/inventory.toml
ln -sf "$PWD/control/superalloy-ctl" ~/.local/bin/superalloy-ctl
superalloy-ctl status
```

See [control/README.md](control/README.md) for `superalloy-ctl` commands and
[clink/README.md](clink/README.md) for benchmarking and telemetry.
