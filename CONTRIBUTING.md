# Contributing

Issues and pull requests are welcome.

- Run `make check` before pushing: ruff, `mypy --strict` and pytest must be
  clean, the same gate CI runs.
- A function that comes from Limen keeps a test that compares it with Limen's
  code on fixed inputs (`tests/limen_reference.py`, or Limen's own tests moved
  here as they are).
- Calibration is a parameter: no new default threshold or weight unless it
  switches something off or comes from a cited measure.
- No import of `limen`: the application stands on this package, never the
  other way round. The joins take the libraries' types by their shape.
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/).
- Contributions are accepted under the project's license, Apache-2.0
  (section 5 of the license: inbound = outbound). No separate CLA.
