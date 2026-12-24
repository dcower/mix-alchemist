# Third-Party Notices

`mix-alchemist` is licensed under the **MIT License**. No third-party
model weights, commercial plugins, or copyrighted reference audio files are
redistributed in this repository.

## Required Runtime Dependencies

- **`dsp-graph`** (MIT): PyTorch-to-JSFX differentiable DSP compiler.
  https://github.com/dcower/dsp-graph
- **`reaper-kit`** (MIT): Standalone pure-stdlib `.rpp` SDK and zero-PyTorch headless JSFX renderer.
  https://github.com/dcower/reaper-kit
- **NumPy** (BSD-3-Clause), **SciPy** (BSD-3-Clause), **PyTorch** (BSD-3-Clause)
- **soundfile** (BSD-3-Clause), **pyloudnorm** (MIT)

## Optional Runtime Dependencies (`[dsp]`, `[neural]`, `[reaper]`)

- **`librosa`** (ISC), **`scikit-learn`** (BSD-3-Clause), **`cma`** (BSD-3-Clause),
  **`matplotlib`** (PSF-based)
- **`torchaudio`** (BSD-2-Clause), **`transformers`** (Apache-2.0),
  **`audiobox-aesthetics`** (CC-BY-4.0 / MIT code — user downloads at runtime),
  **`demucs`** (MIT code / pretrained weights fetched by user at runtime)
- **`jpcima/ysfx`** (Apache-2.0): Fetched from upstream source only when a user
  explicitly runs `reaper-kit`'s optional native bridge build script (`src/reaper_kit/render/native/build.sh`).

## Explicitly Not Bundled

- Third-party commercial DAW plugins and audio assets are never included.
- GPLv3 and CC-BY-NC third-party libraries/weights are excluded from package
  dependencies and extras.
