# Contributing

Start with the [research question](README.md) and [study criteria](docs/design.md). Prefer a reproducible interaction with reference observations over a new framework. Reuse upstream scenes and controllers where possible.

## Before coding

Open an Issue first for public API or file format changes, new runtime dependencies, motion backends or grasp models, and removal or renaming of scenarios, scripts or assets. Explain the problem, affected code, compatibility and acceptance evidence.

## Verification

```sh
python -m pip install -e ".[dev]"
python -m pytest tests -q
python -m compileall -q robotsmith tests
git diff --check
```

Include a near miss for each new success check. Record the source, revision and license of external assets. Distinguish static checks, synthetic tests and measured rollouts. For simulator behavior changes, run the real GPU workload and report hardware, software versions, scene, seeds and results.

## Pull requests

All changes go through reviewed pull requests with passing checks. Keep one topic per branch from `main`; no direct pushes, force pushes or branch deletion on protected `main`. Use `area: resulting behavior` for commit subjects. Remove replaced paths and their obsolete tests. Document user-facing changes in [CHANGELOG.md](CHANGELOG.md).

Follow the [AI policy](AI_POLICY.md) and [code of conduct](CODE_OF_CONDUCT.md). Do not commit credentials, private paths, hostnames, prompts, rollout output or unlicensed assets. Report security issues [privately](SECURITY.md).
