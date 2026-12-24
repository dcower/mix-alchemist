# Mix Alchemist

**Neuro-symbolic end-to-end differentiable multitrack mixing & mastering engine**, built on **`dsp-graph`** and the standalone zero-PyTorch **`reaper-kit`** SDK (re-exported at `mix_alchemist.reaper`), pure-DSP audio auditing (`mix_alchemist.audit`), and **47 clean REAPER JSFX** files (+ `lib_core.jsfx-inc`).

- **Compiler (`dsp-graph`)**: [dcower/dsp-graph](https://github.com/dcower/dsp-graph) — write audio DSP once in Python; compile to differentiable PyTorch/MPS and real-time JSFX.
- **REAPER SDK (`reaper-kit`)**: [dcower/reaper-kit](https://github.com/dcower/reaper-kit) — standalone pure-stdlib `.rpp` SDK + zero-PyTorch headless JSFX renderer.
- **Interactive Explainer & Showcase**: [dcower/mix-alchemist-site](https://github.com/dcower/mix-alchemist-site) — live A/B multitrack demos in the browser.

## Architecture

```mermaid
flowchart LR
    Stems["Multitrack Stems\n(or REAPER .rpp)"] --> Topo["TrackTopology\n(roles, L/R pairs, unmask edges)"]
    Topo --> Graph["DiffMixGraph\n(faders, EQ, dynamics, FDN, unmask)"]
    Graph --> Opt["Gradient + Hybrid Optimizer\n(PyTorch CPU / MPS / CUDA)"]
    Opt --> Audit["mix_alchemist.audit\n(LUFS, ERB, phase, anomalies)"]
    Opt --> RK["reaper-kit (external, zero-PyTorch)\n(lint, patch, splice, render)"]
    RK --> JSFX["47 Clean JSFX Files\n+ lib_core.jsfx-inc"]
```

## Highlights

- **External `reaper-kit` Re-Export (`mix_alchemist.reaper`)**: Clean one-way re-export seam over standalone [dcower/reaper-kit](https://github.com/dcower/reaper-kit) for inspecting, linting, patching, splicing, freezing, and headlessly rendering `.rpp` projects without pulling PyTorch into REAPER tooling.
- **Differentiable Mixing Engine (`mix_alchemist.engine`)**: `DiffMixGraph` + `TrackTopology` + `mix_optimizer` optimize faders, panning, parametric EQ, dynamic unmasking, resonance suppression, bus glue, FDN depth, and mastering ceilings directly through differentiable DSP (`dsp-graph`).
- **Pure-DSP Integrity & Translation Audits (`mix_alchemist.audit`)**: Crossband seam/click detection, anomaly scanning, LUFS/true-peak metering, and playback-system translation checks.
- **47 Clean JSFX Files (`jsfx/alchemist/`)**: Sample-accurate real-time counterparts (+ `lib_core.jsfx-inc`) for studio EQ, dynamics, M/S sculpting, sub contouring, phase alignment, and lookahead limiting.

## 60-Second Synthetic 4-Stem Quickstart (No REAPER, No Downloads)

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
1. **`01_drums.wav`**: 120 BPM kick + snare + hi-hat — intentionally `-6 dB` quiet with 350 Hz boxiness.
2. **`02_bass.wav`**: Saw/sine root bassline — masking the kick at 60–100 Hz with wide sub stereo energy.
3. **`03_chords.wav`**: Detuned stereo pad/chords — harsh peak at 4.8 kHz clashing with the lead at 1.5–3 kHz.
4. **`04_lead.wav`**: Melodic pluck lead — slightly off-center and buried behind chords.

`quickstart_mix.py` outputs `raw_sum.wav`, `mixed_master.wav`, `mix_report.json`, and prints before/after **LUFS**, **true peak**, and **ERB spectral error**.

## Optional Extras

- `mix-alchemist[dsp]`: `librosa`, `scikit-learn`, `cma`, `matplotlib`
- `mix-alchemist[neural]`: `torchaudio`, `transformers`, `audiobox-aesthetics`, `demucs` (user fetches weights at runtime)
- `mix-alchemist[reaper]`: uses external `reaper-kit` for pure-Python `.rpp` tooling; build the optional native Apache-2.0 `ysfx` bridge from [dcower/reaper-kit](https://github.com/dcower/reaper-kit) (`src/reaper_kit/render/native/build.sh`)

## Interactive Showcase Deployment

The live A/B showcase and explainer are hosted separately in [dcower/mix-alchemist-site](https://github.com/dcower/mix-alchemist-site) to keep this repository lightweight. [`.github/workflows/pages.yml`](.github/workflows/pages.yml) checks out `dcower/mix-alchemist-site` on `workflow_dispatch` or `repository_dispatch` (`deploy-site`) and deploys it to GitHub Pages (`https://dcower.com/mix-alchemist/` and `/mix-alchemist/explainer/`).

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
