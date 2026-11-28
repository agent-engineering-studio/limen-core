# Security

If you find a vulnerability, do not open a public issue: use the private
report of the repository ("Report a vulnerability" in the Security tab), with
the version, the steps to reproduce it and what it allows. You will get an
answer within 7 days.

What the project handles, to judge a report:

- **No personal data, no accounts, no network.** limen-core is pure functions:
  it reads no URL and opens no connection. The only file it reads is the
  calibration, from the folder the application names.
- **The calibration is trusted input.** The YAML files are parsed with
  `yaml.safe_load` and validated by pydantic; whoever names the folder is
  responsible for what is in it.
- **`tools/measure_motion_asof.py`** reads dated landslides from IdroGEO and
  EGMS tables from disk; it is a measuring tool, not part of the package.
