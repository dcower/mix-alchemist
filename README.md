# Mix Alchemist — Interactive Mix & Master Walkthrough

Interactive web showcase documenting 8 iterative 3-stem remix & mastering passes for **RATAN — "05 Permeate"** (original mix through v1–v8, including synchronized real-time A/B MP3 playback, 32-band spectral & M/S stereo width charts, 8-section temporal automation lanes, and blind A/B listening evaluation results).

**Live Showcase:** https://ratan.band/mix-alchemist/ (also redirects from https://ratan-band.github.io/mix-alchemist/)

## Rebuilding Locally

```bash
uv run build_walkthrough.py
```

To safely sync new metrics JSONs and own-song MP3 clips from a local working directory (automatically excluding `.wav`/`.flac` masters and any third-party reference audio):

```bash
uv run build_walkthrough.py --sync-from /Users/dcower/musicmix/iterations
```

## Audio Rights Note

This repository contains **only** lightweight MP3 excerpts of RATAN's own recording ("05 Permeate"). No third-party copyrighted audio files are included; reference spectral/stereo curves are stored strictly as numeric 32-band measurements.
