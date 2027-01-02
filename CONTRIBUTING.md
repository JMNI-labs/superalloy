# Contributing to `superalloy`

Thank you for contributing to `superalloy`. Dependencies flow strictly one way:
`grain` ← `superalloy` ← `alloys` (and `grain` ← `superalloy` ← `diffusion-alloys`).
Core `smelt` never imports `alloys` or `diffusion-alloys`, and `forge` contains
zero Python and zero model-family branches.

## Workflow

- **Trunk-based PRs to `main`:** Do not commit directly to `main`. Create a
  linked worktree and branch off `origin/main` (for example:
  `feat/<scope>-<slug>`, `fix/<scope>-<slug>`, or `perf/<scope>-<slug>`).
- **Squash-merge & Conventional Commits:** All PRs target `main`, squash-merge
  linearly, and auto-delete their head branch. Use Conventional Commit titles
  such as `feat(forge): ...`, `fix(smelt): ...`, or `docs(quickstart): ...`.
- **Cross-repo DAG order:** Link upstream dependencies (`Depends on
  JMNI-labs/grain#N`) and merge strictly bottom-up: `grain` → `superalloy` →
  `alloys` / `diffusion-alloys`.
- **Prohibited AI Models:** Contributions authored, generated, or assisted by
  **Anthropic / Claude models or tools** (including Claude Code, Claude API,
  Claude.ai, or any Claude model) are **prohibited** across all JMNI Labs
  repositories. PRs or commits using Claude models or carrying Claude/Anthropic
  attribution (such as `Co-Authored-By: Claude` or `Generated with Claude Code`)
  are automatically rejected.
- **License, CLA Sign-off & AI Disclosure:** This repository is dual-licensed
  under `AGPL-3.0-or-later` and a Commercial License from JMNI Labs LLC (see
  [LICENSE](LICENSE), [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md), and
  [CLA.md](CLA.md); `clink/` remains Apache-2.0). External contributors must
  include the following in their PR description (or first PR comment) before
  merge. `Signed-off-by:` must be a **human** name and email (a model cannot
  legally sign `CLA.md`); disclose any permitted AI assistance on
  `AI-assisted-by:`:

  ```text
  Signed-off-by: Your Name <you@example.com> (agreeing to CLA.md)
  Discord: your_discord_handle
  AI-assisted-by: none (or model name — Anthropic/Claude models are prohibited)
  ```

  Maintainers commit as `Nero <7368070+nero-@users.noreply.github.com>`.

## Pull Request Description

Every PR must stand on its own and answer four questions in order (see
[.github/pull_request_template.md](.github/pull_request_template.md)):

1. **Why is this change proposed?**
2. **What exactly changed?**
3. **What benefit or result is claimed?**
4. **What evidence supports those claims?**

## Verification

```sh
# Pure-Python preparation & core-boundary tests
pytest tests/preparation/ -W error

# Rust build & tests (zero warnings)
RUSTFLAGS="-D warnings" cargo test --locked --release --manifest-path forge/Cargo.toml
RUSTFLAGS="-D warnings" cargo build --locked --release --manifest-path superalloy-cli/Cargo.toml --bin superalloy
otool -L superalloy-cli/target/release/superalloy | grep -i python && exit 1 || echo "OK: zero libpython"
```

See [AGENTS.md](AGENTS.md) for architectural invariants and [QUICKSTART.md](QUICKSTART.md)
for local setup. Local research logs and raw hardware receipts live in
`research/` outside git tracking.
