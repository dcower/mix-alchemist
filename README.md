# Mix Alchemist — Multi-Track Interactive Mix & Master Walkthrough

Interactive multi-track web showcase documenting iterative remix, neural evaluation, evolutionary mastering, and real multi-track REAPER stem mixing passes for **RATAN — "Permeate"** (`orig`–`v16`, Champion `v16`), **RATAN — "Heartbeat"** *(unreleased)* (`orig`–`v10`, Champion `v9`), **RATAN — "Heartbeat (REAPER Stems)"** *(unreleased)* (`orig`–`v52`, Champion `v52`, 19-stem closed-loop REAPER mix across 12 full-song clips `00:15`–`13:20`), and **RATAN — "Looking Up (REAPER Stems)"** *(unreleased)* (`orig`–`lu_073`, Champion `lu_073`, full-section musical automation across 13 full-song clips `00:15`–`23:45`), and **RATAN — Drain ("Drain" & "Introspect")** *(released album, Tier-2 & Tier-3 neutral-stem benchmarks)* — featuring a mastering-console Track Switcher with URL hash persistence, gapless time-synced A/B MP3 playback with Track ReplayGain loudness matching, a live Web Audio Monitor Switcher (`Studio` / `Phone Mono` / `Car` / `Earbuds`), live 60 fps Web Audio RTA / Tonal Balance / Stereo S−M + Phase Correlation meters, an interactive Automation & Mix-Action Timeline, and sortable version comparison tables.

**Live Showcase:** https://dcower.github.io/mix-alchemist/

## Rebuilding Locally

```bash
uv run build_walkthrough.py
```

To safely sync new metrics JSONs and own-song MP3 clips across all tracks from a local working directory (automatically excluding `.wav`/`.flac` masters and any third-party reference audio):

```bash
uv run build_walkthrough.py --sync-from /Users/dcower/musicmix/iterations
```

## Audio Rights Note

This repository contains **only** lightweight MP3 excerpts of RATAN's own recordings ("Permeate", "Drain", "Introspect", plus unreleased works-in-progress "Heartbeat" and "Looking Up"). No third-party copyrighted audio files are included; target spectral/stereo profiles are stored strictly as numeric 32-band measurements.
