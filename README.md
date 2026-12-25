<p align="center">
  <img src="docs/assets/banner.svg" alt="mix-alchemist" width="760">
</p>

<p align="center">
  <a href="https://github.com/dcower/mix-alchemist/actions/workflows/ci.yml"><img src="https://github.com/dcower/mix-alchemist/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-3b7be0?style=flat" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-34a886?style=flat" alt="License: MIT"></a>
  <a href="https://dcower.com/mix-alchemist/"><img src="https://img.shields.io/badge/live_demo-showcase-e0483d?style=flat" alt="Live Demo"></a>
</p>

Differentiable multitrack mixing and mastering engine built on **`dsp-graph`**, **`reaper-kit`** (re-exported at `mix_alchemist.reaper`), pure-DSP audio auditing (`mix_alchemist.audit`), an interactive local 5-bus Mixing Studio (`mix_alchemist.studio`), and **47 REAPER JSFX** plugins (+ `lib_core.jsfx-inc`).

> **Live Interactive Showcase:** Compare before/after A/B multitrack mixes in the browser at **[dcower.com/mix-alchemist](https://dcower.com/mix-alchemist/)** and walk through the stage-by-stage DSP pipeline at **[dcower.com/mix-alchemist/explainer](https://dcower.com/mix-alchemist/explainer/)**.

## Ecosystem

| Repository | Role |
| :--- | :--- |
| **[mix-alchemist](https://github.com/dcower/mix-alchemist)** | Differentiable mixing & mastering engine, 5-bus Studio UI, CLI, pure-DSP audit suite, and 47 JSFX plugins |
| **[dsp-graph](https://github.com/dcower/dsp-graph)** | Audio DSP compiler — write filters, dynamics, and reverbs once in Python; target PyTorch/MPS and real-time JSFX |
| **[reaper-kit](https://github.com/dcower/reaper-kit)** | Pure-Python `.rpp` project SDK (inspect, lint, patch, splice, freeze) and headless JSFX renderer |
| **[mix-alchemist-site](https://github.com/dcower/mix-alchemist-site)** | Browser A/B multitrack showcase and interactive explainer deployed to GitHub Pages |

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Mix Alchemist Architecture" width="100%">
</p>

- **Bands 1–2 (Ingest & Warmstart):** Parses multitrack stems/`.rpp`, reference audio (`--ref` / `--ref-stems`), and `mix_brief.json` into a `TrackTopology` DAG, stratified DNA profiles, and a zero-shot HyperNet warmstart (`θ₀`).
- **Band 3 (`DiffMixGraph` + `DiffJudge`):** Runs exact reverse-mode optimization on PyTorch/MPS through 5 differentiable DSP stages with multi-resolution ERB/perceptual objectives, `CVaR-p95` tail guards, Phase-C ALM floors, and ConFIG gradient balancing.
- **Band 4 (Hybrid Polish & Compilation):** Refines top candidates with 6-D active-subspace SCBO (`neural_worker` over POSIX SHM), smooths dynamic automation via `NeuralMixControlField`, and compiles via `reaper-kit` to an editable `.rpp` + **47 JSFX** plugins.
- **Band 5 (Human-in-the-Loop Co-Pilot):** Exports 5-bus stems into `mix-alchemist studio` for live A/B/C/D exploration, steering (`human_steering.json`), and compact LLM co-pilot digests (`inspect-run --json`), looping directly back into `mix-alchemist iterate`.

## Components

- **`mix_alchemist.engine`**: `DiffMixGraph`, `TrackTopology`, `mix_optimizer`, `human_steering`, `mix_iterator`, and the modular 5-stage pipeline (`engine/pipeline/`, `engine/polish/`) for faders, panning, EQ, dynamic unmasking, resonance suppression, bus glue, FDN depth, and mastering ceilings.
- **`mix_alchemist.studio`**: Local HTTP server and browser UI serving a 5-bus 48 kHz live WebAudio mixer, A/B/C/D direction Explorer & Grafter, and steering export (`human_steering.json`) with an optional LLM co-pilot prompt.
- **`mix_alchemist.audit`**: Pure-DSP integrity and translation checks (crossband seam/click detection, anomaly scanning, LUFS/true-peak metering, playback-system translation) plus the optional neural worker client (`neural_client.py`).
- **`mix_alchemist.reporting`**: Compact run digests (`inspect_run`), standalone explainer bundle export, audition pack generation, DSP chain SVG diagramming, and parity probing utilities.
- **`mix_alchemist.reaper`**: One-way re-export of standalone [dcower/reaper-kit](https://github.com/dcower/reaper-kit) for inspecting, linting, patching, splicing, freezing, and headlessly rendering `.rpp` projects.
- **`jsfx/alchemist/`**: 47 real-time JSFX counterparts (+ `lib_core.jsfx-inc`) for studio EQ, dynamics, M/S sculpting, sub contouring, phase alignment, and lookahead limiting.

## Flagship CLI & Human-in-the-Loop Workflow

`mix-alchemist` ships a lazy-loaded CLI (`--help` stays `< 100 ms`) built around an iterative loop: author a mix brief, generate one mix or several contrasting directions, audition and steer them in the browser, harmonize your edits back into the graph, and inspect compact run digests.

```bash
# 1. Initialize, validate, or inspect compiled deterministic priors from a mix brief
mix-alchemist brief --init --preset rock --out mix_brief.json
mix-alchemist brief --validate mix_brief.json
mix-alchemist brief --explain mix_brief.json

# 2. Run a single mix (choose --profile auto|full|dsp-only; pass optional --ref / --ref-stems)
mix-alchemist mix --input ./stems --out-dir ./run_01 \
  --mode standard --brief mix_brief.json --profile auto \
  --ref ./reference.wav --ref-stems ./ref_stems

# 3. Explore contrasting mix directions sharing Stage 1+2 optimization (exports 5-bus studio_pack by default)
mix-alchemist explore --input ./stems --out-dir ./explore_01 \
  --mode fast --directions warm,punchy,wide,open --profile auto

# 4. Launch the local 5-bus 48 kHz WebAudio Studio (A/B/C/D Explorer & Grafter + LLM Co-Pilot prompt)
mix-alchemist studio ./explore_01 --port 8770

# 5. Apply exported human_steering.json and harmonize a new iteration
mix-alchemist iterate ./explore_01 \
  --steering ./human_steering.json --out ./run_02 \
  --harmonize-steps 24 --lam-anchor 3.0 --profile auto

# 6. Emit a compact <= 2 KB digest for scripts or co-pilot prompts
mix-alchemist inspect-run ./run_02 --json

# 7. Manage the optional persistent neural scoring worker
mix-alchemist neural status --json
mix-alchemist neural start --device auto
mix-alchemist neural stop
```

Key flags across `mix`, `explore`, and `iterate`:

- **`--profile auto|full|dsp-only`**: `dsp-only` runs purely with DSP objectives (no neural runtime needed); `full` requires `mix-alchemist[neural]` (exits with code `3` if unavailable); `auto` uses the neural worker when available and falls back cleanly.
- **`--ref-stems <dir>`**: Provide pre-separated reference stems from any external separator instead of running built-in stem separation.
- **`--studio-stems` / `--no-studio-stems`**: Control export of the 5-bus `studio_pack/` stems used by `mix-alchemist studio` (off by default for `mix`, on by default for `explore` and `iterate`).

## Quickstart (Synthetic 4-Stem Demo, CPU)

```bash
# Local editable dev setup across sibling checkouts
uv venv && source .venv/bin/activate
uv pip install -e ../dsp-graph -e ../reaper-kit -e ".[dsp,dev]"

# Generate 4 deterministic 10s stems with intentional mix flaws
python examples/make_synthetic_stems.py --out /tmp/demo_stems

# Run DiffMixGraph optimization + reaper-kit lint smoke (< 60s CPU)
python examples/quickstart_mix.py --input /tmp/demo_stems --out-dir /tmp/demo_out
```

What the synthetic fixture tests:

1. **`01_drums.wav`**: 120 BPM kick + snare + hi-hat — `-6 dB` quiet with 350 Hz boxiness.
2. **`02_bass.wav`**: Saw/sine root bassline — masking the kick at 60–100 Hz with wide sub stereo energy.
3. **`03_chords.wav`**: Detuned stereo pad/chords — harsh peak at 4.8 kHz clashing with the lead at 1.5–3 kHz.
4. **`04_lead.wav`**: Melodic pluck lead — off-center and buried behind chords.

`quickstart_mix.py` outputs `raw_sum.wav`, `mixed_master.wav`, `mix_report.json`, and prints before/after **LUFS**, **true peak**, and **ERB spectral error**.

## Optional Extras

- **`mix-alchemist[dsp]`**: `librosa`, `scikit-learn`, `cma`, `matplotlib`
- **`mix-alchemist[neural]`**: `torchaudio`, `transformers`, `audiobox-aesthetics`, `demucs`
- **`mix-alchemist[reaper]`**: uses external `reaper-kit` for `.rpp` tooling; build the optional native Apache-2.0 `ysfx` bridge from [dcower/reaper-kit](https://github.com/dcower/reaper-kit) (`src/reaper_kit/render/native/build.sh`)
- **`mix-alchemist[dev]`**: `pytest`, `ruff`, `mypy`

## Interactive Showcase Deployment

The A/B showcase and explainer live in [dcower/mix-alchemist-site](https://github.com/dcower/mix-alchemist-site). [`.github/workflows/pages.yml`](.github/workflows/pages.yml) checks out `dcower/mix-alchemist-site` on `workflow_dispatch` or `repository_dispatch` (`deploy-site`) and deploys it to GitHub Pages (`https://dcower.com/mix-alchemist/` and `/mix-alchemist/explainer/`).

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
