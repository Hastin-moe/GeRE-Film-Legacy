# Changelog (`Photo-cull-GeRE-film`)

Dates are in Asia/Shanghai (`UTC+8`).

---

## `1.0-beta-GeRE-win` (2026-12-02 – 2026-12-06 · Branch `win-cuda-port`)

- **Cross-Platform Thumbnail ICC & CMYK Fidelity Fix (`2026-12-02` – `2026-12-06`)**:
  - Restricted macOS `_quartz_thumbnail()` in `photo_cull_film/session.py` strictly to `RAW_EXT` and `.heic/.heif/.hif` so `.jpg/.png/.tiff` thumbnails consistently use curve-aware `float32` linear-light area downsampling with intact embedded and `EXIF ColorSpace=2` Adobe RGB ICC profiles (`30/30` stub + `54/54` `--real` parity tests passed).
- **Windows 11 + NVIDIA CUDA Port & `4:4:4 / 4:2:2 / 4:2:0` Chroma Subsampling (`2026-12-02`)**:
  - Unified Metal / CuPy CUDA backend (`accel/xp.py`), 3 custom NVRTC CUDA `RawKernel`s (`pcf_iir_cols`, `pcf_poisson` / `pcf_emulsion`, `pcf_chroma_bilateral_1d`), `cuFFT` diffusion, selectable `444/422/420` JPEG & HEIF chroma subsampling, curve-aware linear-light preview scaling, and Windows PyInstaller packaging (`tools/build_win_app.py`).

---

## `1.0-beta-GeRE` (2026-11-24 – 2026-11-29)

- **Standalone `PhotoCullFilm.app` Bundle & Loupe Viewer `WKWebView` Fix (2026-11-29)**:
  - Added `film_desktop.py`, `packaging/photo-cull-film.spec`, amber 35mm sprocket icon, and `tools/build_mac_app.py` to produce a standalone, zero-CLI macOS app (`--selftest 9/9` passed).
  - Resolved `lensfunpy` vs `exiv2` duplicate `libintl.8.dylib` `@rpath` symbol collision via `@loader_path` binding and ad-hoc re-signing.
  - Bundled portable Protocol v1 `Contents/Resources/plugin-manifest.json` (`"runtime": "~/.photo-cull/apps/film.json"`) for automatic zero-config discovery by `PhotocullGeRE.app` (verified with clean-`HOME` end-to-end dual-app handoff).
  - Fixed Loupe Viewer (`viewer.html`) displaying empty state inside `PhotocullGeRE.app` (`WKWebView` cross-origin `iframe` `localStorage` partitioning) by adding server-side `GET/POST /api/view/sync` state bus, 5-language explanatory guidance, and live dark/light theme sync.
- **4-Stage Zero-Chroma-Noise Photochemical Pipeline (2026-11-28)**:
  - **Stage 1 (`accel/chroma_nr.py`)**: Fused Metal GPU luma-guided edge-preserving RAW chroma NR (`0.278 s` on 50 MP `.ARW`, `< 80 MB` peak GPU memory, bit-exact luminance, `< 0.001` isoluminant red/green edge bleed); fixed `Apple RAW` (`CIRAWFilter`) compatibility with `lensfun` GPU lens correction.
  - **Stage 2 (`accel/grain.py`)**: Negative CMY density residual projection along each stock's neutral H&D axis (`grain_chroma = 0%` default pure silver-halide grain, `15–30%` 8 μm dye-cloud scatter, `100%` original `spektrafilm` 3-channel grain), unified across all 5 profiles including CPU float64 `darkroom` and tiled Loupe Viewer.
  - **Stage 3 (`accel/gpu_sim.py` & `cpu_tiled.py`)**: Chroma-preserving luminance unsharp-mask scanner sharpening.
  - Verified on 50 MP Sony α1 II `.ARW`: **`-68.3%`** GPU chroma noise (`C/L: 1.54× → 0.46×`) and **`-68.1%`** CPU darkroom chroma noise; `29/29` stub + `53/53` `--real` tests passed.
- **Scene Meter Lock & Fast `.RW2` Header Inspection (2026-11-28)**:
  - Added `POST /api/lock_exposure` (`Lock Meter`) to convert current `ae_ev` into locked manual EV, preventing auto-exposure breathing across burst sequences.
  - Added 64 KB `exifread` header fallback in `session.inspect_photo()`, accelerating Panasonic `.RW2` click inspection **`316×`** (`1,336.90 ms → 4.23 ms`).
- **5-Language Darkroom UI, `lensfun` GPU Grid Cache & M1 8 GB Optimization (2026-11-26 – 2026-11-27)**:
  - Added zero-dependency 5-language UI (`en`, `zh-CN`, `zh-TW`, `ja`, `ko`) synced with `PhotocullGeRE`.
  - Cached 1440P `lensfun` distortion/vignette grids (`_LENS_GRID_CACHE`) on Metal GPU (`231.4 ms → 47.1 ms`, **`4.9×`**, exact `0.0` pixel error).
  - Upgraded to instant `< 10 ms` 1440P preview with sticky **"Develop (1440P)"** button, 34 built-in presets, Contact Sheet (`C`), A/B Reference Split (`\`), Protocol v1.1 curated batch reel, `DCIM` zero-write protection, and M1 8 GB (`≤ 10 GB`) adaptive GPU memory limits + `clear_gpu_cache()`.

---

## `1.0-beta` (2026-11-09 — Pre-GeRE Baseline)

- Separated Film Lab into an independent GPLv3 plugin communicating over local HTTP + Protocol v1 (`~/.photo-cull/plugins/film.json`).
- Implemented Apple Silicon MLX Metal GPU re-implementation of `spektrafilm`'s full pipeline, emulsion-fixed Poisson grain model, full-resolution Loupe Viewer with tiled local rendering (`process_region`), 5 processing profiles, optical diffusion filters (FFT), HEIF/HDR HEIF export, and memory-mapped disk cache (`diskcache.py`).

---

## `0.1.0` (2026-11-01 — Initial Release)

- Initial `spektrafilm`-powered film development plugin with browser darkroom UI and local CLI.
