# Mix Alchemist — Multi-Track Interactive Mix & Master Walkthrough

Interactive multi-track web showcase documenting iterative 3-stem remix, neural evaluation, and evolutionary mastering passes for **RATAN — "Permeate"** (`orig` through `v16`) and **RATAN — "Heartbeat"** (including a top-level Track Switcher, synchronized real-time A/B MP3 playback with Track ReplayGain loudness matching ON by default, 32-band spectral & M/S stereo width charts, temporal section automation lanes, and strict zero-context blind A/B evaluation audits).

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
