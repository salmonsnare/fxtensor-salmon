# Contributing to FXTensor

Thank you for considering a contribution. FXTensor is a small Python library for finite Markov kernels, maintained by one person in spare time. Clear bug reports, tests, and documentation help more than large unsolicited rewrites.

By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Project vision and scope

FXTensor represents a finite Markov kernel as a NumPy array with a domain, a codomain, and optional string labels and axis names. The public API is `fxtensor_salmon.FXTensor`. Composition, tensor product, copy, discard, conditioning, Bayesian inversion, independence, exchangeability, and named-axis operations are methods on that class.

In scope:

- Finite-set Markov kernels and states, including labeled and unlabeled profiles
- Operations that match the Markov-category reading used in the documentation
- The optional DisCoPy bridge (`fxtensor-salmon[discopy]`, Python 3.10+)
- Tests, examples, and bilingual documentation that stay consistent with the library

Out of scope:

- Continuous distributions, sampling engines, and automatic differentiation
- A general tensor algebra unrelated to finite Markov kernels
- Breaking changes to existing method names or profile conventions without a prior issue and a documented migration

If a request sits outside this scope, the maintainer may decline it and suggest a fork or a separate package.

## Ways to contribute

- Report a bug with a minimal reproduction
- Propose a feature that fits the scope above
- Improve documentation, examples, or translations
- Add tests for an existing behavior
- Fix a confirmed bug

Open an issue before a large change so the design can be agreed first. Small documentation fixes can go straight to a pull request.

## Development setup

The library needs Python 3.8 or newer. CI currently tests 3.8, 3.12, and 3.13.

```bash
git clone https://github.com/salmonsnare/fxtensor-salmon.git
cd fxtensor-salmon
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Python 3.10 or newer, install the DisCoPy extra as well if you touch that bridge:

```bash
pip install -e ".[discopy]"
```

Documentation builds need Python 3.10 or newer:

```bash
pip install -e ".[docs]"
```

## Tests and checks

Run the test suite from the repository root:

```bash
pytest
```

CI also runs Ruff on the files listed in `.github/workflows/ci.yml`:

```bash
ruff check src tests/test_fxtensor.py tests/test_discopy.py tests/test_independence.py
```

Documentation checks, matching `.github/workflows/docs.yml`:

```bash
python docs/check_examples.py
sphinx-build -W --keep-going -b html docs/en docs/_build/html/en
sphinx-build -W --keep-going -b html docs/ja docs/_build/html/ja
```

`docs/build.sh` runs the example check and both Sphinx builds. `sphinx-build -W` treats warnings as errors.

When an issue is resolved, add a corresponding TikZ figure as described in `docs/en/contributing.rst` and `docs/_static/figures/README.md`.

## Pull request guidelines

1. Branch from `main`. Use a short descriptive name.
2. Keep the change focused. One bug or one feature per pull request is easier to review.
3. Add or update tests under `tests/` for behavior changes.
4. Keep public methods documented with a short docstring, in the same style as the surrounding module.
5. Update `README.md`, `README-ja.md`, and the Sphinx pages when user-facing behavior changes. Keep English and Japanese docs aligned.
6. Run `pytest` locally. Run the documentation checks when you change docs or examples.
7. Write commit messages in the existing style: a short summary of what changed, optionally with a prefix such as `feat:`, `docs:`, or `chore:`.
8. Fill in the pull request template: summary, related issue, and the test/docs checklist.

The maintainer reviews pull requests against scope, tests, and documentation. A pull request may be declined if it expands the project beyond finite Markov kernels, skips tests, or cannot be maintained.

## Reporting issues

Use the GitHub issue forms:

- [Bug report](https://github.com/salmonsnare/fxtensor-salmon/issues/new?template=bug_report.yml)
- [Feature request](https://github.com/salmonsnare/fxtensor-salmon/issues/new?template=feature_request.yml)

Include the FXTensor version, Python version, a minimal code sample, the observed result, and the expected result. Search existing issues first.

Do not report security vulnerabilities in a public issue. Follow [SECURITY.md](SECURITY.md).

Questions about usage belong in a GitHub issue. See [SUPPORT.md](SUPPORT.md).

## Maintainer response expectations

This is a volunteer, solo-maintainer project. There is no paid support rotation.

- Expect a first response on a new issue or pull request within about 14 days. Security reports are handled on the timeline in [SECURITY.md](SECURITY.md).
- If you have not heard back after 14 days, a polite ping on the same thread is welcome.
- Review may take longer when the change is large, when documentation in both languages is required, or when the maintainer is away.
- Silence is not acceptance. Please wait for an explicit review before assuming a change will be merged.

These limits are intentional. They keep the project sustainable. Thank you for your patience.
