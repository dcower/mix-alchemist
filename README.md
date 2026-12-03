# Mix Alchemist — Multi-Track Interactive Mix & Master Walkthrough

Interactive multi-track web showcase documenting iterative remix, neural evaluation, evolutionary mastering, and real multi-track REAPER stem mixing passes for **RATAN — "Permeate"** (`orig`–`v16`, Champion `v16`), **RATAN — "Heartbeat"** (`orig`–`v10`, Champion `v9`), and **RATAN — "Heartbeat (REAPER Stems)"** (`orig`–`v29`, 19-stem closed-loop REAPER mix across 12 full-song clips `00:15`–`13:20`, Stage-1 Champion `v23`: `BT_v6 -5.19` / `Breed 70.9` / `Full-Song DSP 100/100`) — featuring a mastering-console Track Switcher with URL hash persistence (`#permeate/v16`, `#heartbeat/v9`, `#heartbeat_stems/v23`), gapless time-synced A/B MP3 playback with Track ReplayGain loudness matching ON by default, live 60 fps Web Audio RTA / Tonal Balance / Stereo S−M + Phase Correlation meters, sortable version comparison table, and strict zero-context blind A/B evaluation audits.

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

This repository contains **only** lightweight MP3 excerpts of RATAN's own recordings ("Permeate" and "Heartbeat"). No third-party copyrighted audio files are included; reference spectral/stereo curves are stored strictly as numeric 32-band measurements.
