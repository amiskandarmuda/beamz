# Contributing to BEAMZ

Thanks for contributing to BEAMZ.

This repository uses a fork-based workflow with `uv` for Python tooling. The examples below assume:

- `origin` points to your fork
- `upstream` points to `QuentinWach/beamz`

If you cloned the upstream repository directly, add your fork as `origin` and the main project as `upstream` before opening a pull request.

## Quick Start

```bash
uv sync --all-extras
make test-fast
```

For the recommended development setup and project tooling, see [DEVELOPMENT.md](DEVELOPMENT.md).

## Keep Your Fork Up to Date

Before starting work, sync your local `main` branch with the upstream project:

```bash
git checkout main
git fetch upstream
git pull --ff-only upstream main
git push origin main
```

## Create a Branch

Create a short-lived branch from `main` for each change:

```bash
git checkout -b fix/short-description
```

Examples:

- `fix/monitor-dft-shape`
- `feature/mode-source-normalization`
- `docs/contributing-guide`

## Develop and Validate

Use `uv`-based commands while iterating:

```bash
make format
make lint
make test-fast
make test
```

If you only need a one-off command, prefer `uv run ...`:

```bash
uv run pytest tests/test_some_module.py -v
uv run python release_version.py --help
```

## Commit and Push

Keep commits focused and use clear messages. Conventional commit style is preferred:

```bash
git add .
git commit -m "fix(simulation): correct source normalization"
git push -u origin fix/short-description
```

Try to keep each pull request scoped to one logical change.

## Open a Pull Request

Open the PR from your fork branch into `QuentinWach/beamz:main`.

Before opening the PR, make sure:

- your branch is rebased or refreshed against the latest `upstream/main`
- formatting and tests pass locally
- the PR description explains the motivation and the main change

## Suggested Contribution Loop

```bash
git checkout main
git fetch upstream
git pull --ff-only upstream main
git push origin main

git checkout -b feature/my-change
uv sync --all-extras
make format
make test-fast

git add .
git commit -m "feat(scope): describe change"
git push -u origin feature/my-change
```

## What to Work On

- Check `TODO.md` for planned features.
- Open an issue if you want to discuss a larger change first.
- Small bug fixes, docs improvements, and missing tests are all useful contributions.
