# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-11-28

### Added

- `limen_core.seismic`: `decayed_pga`, `seismic_factor`, `seismic` and
  `rain_threshold_reduction`, with `Shaking`, `SeismicParams` and
  `ThresholdMemory`. From Limen's `core/scoring/seismic_decay.py`.
- `limen_core.post_fire`: `frp_density`, `frp_severity`, `severity_multiplier`
  and `post_fire_factor`, with `PostFireParams`. From Limen's
  `core/scoring/post_fire.py`; `frp_density` is the division Limen did in SQL.
- `limen_core.agreement`: `pair`, `compare`, `pearson` and `bands`, with
  `Agreement`. From Limen's `core/scoring/wildfire/confronto.py`; the classes
  are the caller's (`classify`), no longer Limen's cutoffs.
- Parity tests against Limen's code at 952edd2, frozen in
  `tests/limen_reference.py`: equal on hundreds of seeded inputs.
