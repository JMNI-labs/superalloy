# Contributing to `superalloy`

Thank you for contributing to `superalloy`. Dependencies flow strictly one way:
`grain` ← `superalloy` ← `alloys`. Core `smelt` never imports `alloys`, and
`forge` contains zero Python and zero model-family branches.

## Workflow

- **Trunk-based PRs to `main`:** Do not commit directly to `main`. Create a
  linked worktree and branch off `origin/main` (for example:
  `feat/<scope>-<slug>`, `fix/<scope>-<slug>`, or `perf/<scope>-<slug>`).
- **Squash-merge & Conventional Commits:** All PRs target `main`, squash-merge
  linearly, and auto-delete their head branch. Use Conventional Commit titles
  such as `feat(forge): ...`, `fix(smelt): ...`, or `docs(quickstart): ...`.
- **Cross-repo DAG order:** Link upstream dependencies (`Depends on
  JMNI-labs/grain#N`) and merge strictly bottom-up: `grain` → `superalloy` →
  `alloys`.
- **Git identity & DCO:** Contributions are submitted under the Apache License
  2.0 (see [LICENSE](LICENSE)). Sign off or attribute commits accurately;
  maintainers commit as `Nero <7368070+nero-@users.noreply.github.com>`.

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
