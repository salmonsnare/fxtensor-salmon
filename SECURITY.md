# Security Policy

## Supported versions

Security fixes are applied to the latest released minor line of `fxtensor-salmon`. Older releases are not patched unless the maintainer judges the issue severe and a backport is practical.

| Version | Supported |
| ------- | --------- |
| 1.5.x   | Yes       |
| < 1.5   | No        |

The current package version is declared in `pyproject.toml`.

## What to report

Report a vulnerability if FXTensor can be made to execute unexpected code, leak data, or otherwise behave unsafely because of a flaw in this library. Examples include unsafe handling of crafted JSON or file input in `from_json` / file I/O, or a dependency issue that this package exposes to callers.

Numerical disagreement, API questions, and ordinary bugs that have no security impact belong in a public GitHub issue. See [SUPPORT.md](SUPPORT.md).

This library trusts the Python process that imports it. It does not sandbox caller-supplied arrays. Passing hostile NumPy objects from an already compromised process is outside the threat model.

## How to report a vulnerability

Please do **not** open a public issue, pull request, or discussion for a suspected vulnerability.

Preferred channel: [GitHub Private Vulnerability Reporting](https://github.com/salmonsnare/fxtensor-salmon/security/advisories/new) for this repository. That form stays private until a fix is ready.

If private reporting is unavailable, email the maintainer at sakesnare@gmail.com with the subject line `FXTensor security report`. Include:

- The affected version
- A description of the issue and its impact
- Steps to reproduce, or a proof of concept
- Any suggested fix, if you have one

## Response timeline

FXTensor is maintained by one volunteer.

- Acknowledgement: within 7 days of the report
- Initial assessment: within 14 days, including whether the report is in scope
- Fix and disclosure: coordinated with the reporter. A GitHub Security Advisory is published after a patched release, or sooner if the issue is already public

Please give the maintainer a chance to release a fix before discussing the issue publicly.

## After a report

The maintainer triages the report, prepares a fix on a private advisory when GitHub private reporting is used, releases a patched version when needed, and notes the fix in the changelog. Credit is given to the reporter unless they ask to remain anonymous.
