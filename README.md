# Photo-cull-GeRE-film (Film Lab · `1.0-beta-GeRE`)

Physically based spectral film development for digital photography, powered by **[`spektrafilm`](https://github.com/andreavolpato/spektrafilm)** and accelerated on **Apple Silicon Metal GPU (`MLX`)** and **Windows 11 NVIDIA CUDA GPU (`CuPy`)**.

`Photo-cull-GeRE-film` (`photo_cull_film`, version **`1.0-beta-GeRE`**) is an independent **GNU GPL v3.0** program and standalone app (**`PhotoCullFilm.app`** on macOS; **`PhotoCullFilm.exe` / `Launch-Film-Lab.bat`** on Windows). It runs standalone in any browser or integrates seamlessly with **[`PhotocullGeRE` (macOS)](https://github.com/Hastin-moe/Photo-cull-GeRE)** and **[`PhotocullGeRE for Windows`](https://github.com/Hastin-moe/Photo-cull-GeRE-for-win-release)** over the open **Protocol v1.1** (`127.0.0.1` HTTP + `plugin-manifest.json`, strictly process-isolated with zero shared code). Prebuilt macOS Apple Silicon releases (`PhotocullGeRE.app` + `PhotoCullFilm.app`) are published on **[`PhotocullGeRE Releases`](https://github.com/Hastin-moe/Photo-cull-GeRE/releases/tag/Pre-A-GeRE-G2)**; Windows 11 + NVIDIA CUDA architecture & real-media benchmarks live in **[`Photo-cull-GeRE-for-win-release`](https://github.com/Hastin-moe/Photo-cull-GeRE-for-win-release)**.

> **Attribution — Spectral Film Modeling Powered by `spektrafilm`**:
> All physical film and paper spectral modeling — negative sensitometry, DIR couplers, emulsion grain statistics, halation, RA-4 / cine print enlarger projection, and scanner color science — is powered by **[spektrafilm](https://github.com/andreavolpato/spektrafilm)** by **Andrea Volpato** (KTH Royal Institute of Technology, Sweden; `GPL-3.0-or-later`, spectral datasets `CC BY-SA 4.0`). `spektrafilm` is installed cleanly from its upstream repository at pinned commit `3bb2c2d` without modifying upstream code. See [LICENSE](LICENSE), [licenses/SPEKTRAFILM_LICENSE.txt](licenses/SPEKTRAFILM_LICENSE.txt), and [licenses/spektrafilm-CITATION.cff](licenses/spektrafilm-CITATION.cff).

---

## Tribute & Improvements Over Upstream `photo-cull-film 1.0-beta`

`Photo-cull-GeRE-film` (`1.0-beta-GeRE`) stands on the shoulders of two foundational works:
1. **[`spektrafilm`](https://github.com/andreavolpato/spektrafilm)** (Andrea Volpato) — providing the measurement-grounded physical spectral film & print science.
2. **The original `photo-cull-film` (`v0.1.0 → 1.0-beta`)** — which pioneered the independent GPLv3 Protocol v1 plugin architecture, the first Apple Silicon MLX Metal GPU port of `spektrafilm`'s pipeline, the emulsion-fixed Poisson grain model, tiled full-resolution Loupe rendering (`process_region`), and memory-mapped disk caching (`diskcache.py`).

Building respectfully on that foundation, **`1.0-beta-GeRE`** introduces five major implementation improvements:

| Area | Original `1.0-beta` Baseline | `1.0-beta-GeRE` Implementation Improvements |
| --- | --- | --- |
| **Chroma Noise & Photochemical Grain** | Independent 3-channel RGB grain + RGB unsharp mask amplified color speckle on high-ISO RAWs; `Apple RAW` silently disabled when `lensfun` was enabled | **4-stage zero-chroma-noise pipeline**: fused Metal GPU luma-guided edge-preserving RAW chroma NR (`0.278 s` on 50 MP, bit-exact luma, `< 0.001` red/green edge bleed), pure silver-halide grain via orthogonal projection in CMY negative density residual space (`grain_chroma = 0%` default; `15–30%` 8 μm dye-cloud diffusion; unified across CPU `darkroom` & GPU), chroma-preserving luminance sharpening (**`-68.2%` chroma noise on 50 MP `.ARW`**), and `CIRAWFilter` + `lensfun` interoperability |
| **Preview Responsiveness & Lens Correction** | Clicked photos triggered immediate heavy rendering; `lensfun` fell back to full-res CPU `scipy.map_coordinates` (~14 s on 50 MP RAW); `.RW2` inspect decoded full RAW (`1,337 ms`) | **`< 10 ms` 1440P embedded preview** with sticky **"Develop (1440P)"** action; Metal GPU sub-pixel `lensfun` resampling + `_LENS_GRID_CACHE` (**`4.9×`** faster at 1440P, `0.0` pixel error); fused `3×3` float32 WB/ACES→ProPhoto matrix; 64 KB `exifread` header fallback (**`316×`** faster `.RW2` inspect: `4.23 ms`) |
| **Darkroom Workflow & Card Safety** | Single-language scrollable panel; per-frame `auto_exposure` caused burst exposure breathing | **5-language zero-chroma darkroom UI** (`en`, `zh-CN`, `zh-TW`, `ja`, `ko`) with 4-step tabs, 34 presets, **Contact Sheet (`C`, ~0.36 s)**, **A/B Split (`\`)**, **Lock Meter** (eliminates burst exposure breathing), Protocol v1.1 curated batch reel, M1 8 GB GPU memory clamp + `clear_gpu_cache()`, and **100% zero-write `DCIM` card protection** |
| **Standalone Distribution (`PhotoCullFilm.app`)** | Required manual CLI Python 3.13 + `uv` setup | Self-contained **`PhotoCullFilm.app`** (`film_desktop.py`, `tools/build_mac_app.py`, `@loader_path` fix for `lensfunpy`/`exiv2` `libintl.8.dylib` collision, `--selftest 9/9`) with portable Protocol v1 `plugin-manifest.json` auto-discovered by `PhotocullGeRE.app` |
| **Embedded `WKWebView` Loupe Viewer** | Cross-window photo handoff relied solely on `localStorage`, breaking inside `PhotocullGeRE.app` due to WebKit cross-origin `iframe` storage partitioning | Added server-side **`GET/POST /api/view/sync`** state bus, automatic registration on `/api/open`, debounced slider sync, 5-language explanatory status messages, and live dark/light theme sync |

---

## Key Features (`1.0-beta-GeRE`)

1. **4-Stage Zero-Chroma-Noise Photochemical Pipeline (`-68.2%` Chroma Noise on 50 MP `.ARW`)**:
   - **Stage 1 · Pre-Film Metal GPU Luma-Guided RAW Chroma NR (`accel/chroma_nr.py`, default `50%`)**: Signed smooth-log opponent-space two-scale à-trous joint bilateral filter in a fused Metal kernel (`0.278 s` on 50 MP `.ARW`, `< 80 MB` peak GPU memory, bit-exact luminance preservation, `< 0.001` isoluminant red/green edge bleed). Also supports macOS `CIRAWFilter` chroma NR alongside `lensfun` GPU lens correction.
   - **Stage 2 · Pure Silver-Halide Negative Density Residual Grain (`accel/grain.py`, default `grain_chroma = 0%`)**: Orthogonally projects only the grain residual `Δd = d_grain − d_clean` along each stock's own neutral-gray H&D curve axis, leaving `d_clean` untouched (zero edge color bleed). Default `0%` yields pure zero-chroma-noise silver-halide grain; `15–30%` simulates physical 8 μm dye-cloud lateral diffusion; `100%` reproduces `spektrafilm`'s original independent 3-channel grain. Unified across all 5 processing profiles including CPU float64 `darkroom`.
   - **Stage 3 · Chroma-Preserving Luminance Scanner Sharpening (`gpu_sim.py` & `cpu_tiled.py`)**: Unsharp mask sharpens luminance only and scales RGB channels proportionally, eliminating the `+33%` chroma noise amplification of naive RGB sharpening.

2. **Apple Silicon Metal GPU Acceleration (`MLX`) & 5 Processing Profiles**:
   - **20 Film Stocks** (Portra 160/400/800, Ektar 100, Pro 400H, Gold 200, UltraMax 400, C200, X-Tra 400, Vision3 50D/250D/200T/500T, Ektachrome 100, Kodachrome 64, Velvia 100, Provia 100F, etc.) & **8 Print Papers** (Portra/Supra/Ultra Endura, Endura Premier, Crystal Archive Type II, Vision 2383/2393).
   - **5 Profiles**: `Sports & Documentary`, `Street & Essay` (default), `Portrait Film`, `Landscape Film` (all Metal GPU), and `Darkroom Precision` (exact float64 CPU `spektrafilm` reference).
   - **Export Formats**: 8-bit JPEG, 10-bit HEIF, and Apple Adaptive **HDR HEIF** (macOS 15+) in Display P3, sRGB, or Adobe RGB with embedded ICC profiles.
   - **Optical Diffusion Filters**: Glimmerglass, Black Pro-Mist, Pro-Mist, CineBloom (taking lens or enlarger lens, FFT-accelerated on Metal GPU matching CPU to `1e-7`).

3. **Modern 5-Language Digital Darkroom UI (`en`, `zh-CN`, `zh-TW`, `ja`, `ko`)**:
   - `< 10 ms` 1440P embedded preview on click with sticky **"Develop (1440P)"** primary action (`Enter` / `⌘Enter`).
   - 34 built-in presets, **Contact Sheet (`C`)** (8 classic stocks rendered in `~0.36 s` on Apple Silicon GPU), **A/B Reference Split (`\`)**, **Lock Meter** (eliminates burst auto-exposure breathing), copy/paste settings (`⌥⌘C`/`⌥⌘V`), batch export, and **100% Full-Resolution Loupe Viewer** (`viewer.html`, synchronized via `/api/view/sync` for `WKWebView` compatibility).
   - **Zero-Write Camera Card (`DCIM`) Safety**: Redirects edit settings to `~/.photo-cull/card-film-edits/` and exports to `~/Pictures/photo-cull-film-export/`.
   - **M1 8 GB Adaptive Protection**: Automatically clamps GPU budget (`budget=0.35`, `pipeline=1`) and releases MLX cache after export/contact sheets.

4. **Standalone `PhotoCullFilm.app` Bundle & Protocol v1 Auto-Discovery**:
   - Builds a self-contained macOS `.app` (`tools/build_mac_app.py` / `Build-Mac-App.command`) bundling Python 3.13, `spektrafilm`, MLX Metal, and `lensfun` (`--selftest 9/9`), writing a portable Protocol v1 manifest (`Contents/Resources/plugin-manifest.json`) automatically discovered by `PhotocullGeRE.app`.

---

## Quick Start (macOS Apple Silicon)

### Run from Source
1. Double-click **`Install-Film-Env.command`** (installs isolated Python 3.13 via `uv`, dependencies, and pinned `spektrafilm` commit `3bb2c2d`; takes ~3–5 minutes on first run).
2. Double-click **`Launch-Film-Lab.command`** to open the darkroom UI in your browser (or launch `PhotocullGeRE.app` to use it as an integrated tab).

### Build Standalone `PhotoCullFilm.app`
Double-click **`Build-Mac-App.command`** or run:
```bash
.venv/bin/python tools/build_mac_app.py
```

---

## Windows 11 + NVIDIA CUDA (`win-cuda-port`)

The `win-cuda-port` branch brings full native **Windows 11 (`x86_64`) + NVIDIA RTX CUDA (`CuPy`)** parity alongside macOS Apple Silicon (`MLX`):

- **Unified Metal / CUDA Facade (`accel/xp.py`)**: Dispatches transparently between Apple Silicon `MLX` and NVIDIA `CuPy`, with 1:1 NVRTC CUDA `RawKernel` ports for modal IIR Gaussian blur, counter-based Poisson/emulsion grain, and 2-scale à-trous RAW chroma NR, plus `cuFFT` optical diffusion (`53/53` `--real` parity tests passed on RTX 4090; 60.4 MP `.DNG` full spectral export in `4.22 s`).
- **Selectable Chroma Subsampling (`4:4:4 / 4:2:2 / 4:2:0`)**: Configurable in both 1440P preview and JPEG / 10-bit HEIF export (`4:4:4` default for highest chroma fidelity, `4:2:2` / `4:2:0` selectable in the 5-language UI).
- **Audited Minimum-Loss Linear-Light Preview & Zero-Decode Inspect**: Full-res decode with exact `ImageCms.getProfileDescription()` ICC decoding (`sRGB`/`P3`, Adobe RGB `γ=563/256`, ProPhoto/ROMM `γ=1.8`, linear ProPhoto `.tiff`/`.exr` via `OpenImageIO` + Bradford matrix), ratio-adaptive linear resize (`INTER_AREA`/`BOX` vs `INTER_CUBIC`/`BICUBIC`), analytical `float32` OETF, bit-exact EXIF orientation (`1..8`), and header-only `inspect_photo` (`0.32 ms` on 50 MP `.JPG`).
- **Windows Host Polish**: `psutil` + Win32 `GlobalMemoryStatusEx` RAM/VRAM detection, Win32 `GetVolumeInformationW` `DCIM` volume labels, STA PowerShell folder dialog, `Launch-Film-Lab.bat`, `Run-Selftest-Win.bat`, and `tools/build_win_app.py`.

### Quick Start (Windows 11 + NVIDIA RTX)
```powershell
# Launch Film Lab in browser (or auto-discovered by PhotocullGeRE for Windows over Protocol v1.1)
.\Launch-Film-Lab.bat

# Run 8-point Windows + CUDA self-test
.\Run-Selftest-Win.bat

# Run full stub + real-hardware CUDA test suites
.venv\Scripts\python.exe tests\run.py
.venv\Scripts\python.exe tests\run.py --real
```

---

## Ecosystem & Related Repositories

| Repository | Platform / Role | Visibility | License |
| --- | --- | :-: | :-: |
| **[`Hastin-moe/Photo-cull-GeRE-film`](https://github.com/Hastin-moe/Photo-cull-GeRE-film)** *(this repo)* | Independent Spectral Film Lab (`MLX` Metal + [`win-cuda-port`](https://github.com/Hastin-moe/Photo-cull-GeRE-film/tree/win-cuda-port) NVIDIA CUDA) | Public | **GPLv3** |
| **[`Hastin-moe/Photo-cull-GeRE`](https://github.com/Hastin-moe/Photo-cull-GeRE)** | Flagship macOS Apple Silicon host docs & Pre-A releases | Public | Proprietary |
| **[`Hastin-moe/Photo-cull-GeRE-for-win-release`](https://github.com/Hastin-moe/Photo-cull-GeRE-for-win-release)** | Windows 11 + CUDA host docs, multi-camera benchmarks & releases | Public | Proprietary |
| **[`Hastin-moe/Photo-cull-GeRE-for-win-srs`](https://github.com/Hastin-moe/Photo-cull-GeRE-for-win-srs)** | Windows 11 host compatibility layer & CUDA darkroom source | Private | Proprietary |
| `Hastin-moe/Photo-cull-GeRE-src` | macOS Apple Silicon main-app source | Private | Proprietary |

### Headless CLI
```bash
.venv/bin/python -m photo_cull_film.cli --list
.venv/bin/python -m photo_cull_film.cli DSC01234.ARW --film kodak_portra_400 --paper kodak_portra_endura --long-edge 4000
```

### Verification Tests
```bash
# Fast stub suite (29 tests, works with any Python 3)
python3 tests/run.py

# Full real-hardware suite (53 tests: Metal GPU vs CPU parity, grain stats, chroma NR)
.venv/bin/python tests/run.py --real
```

---

## Project Structure

```text
Photo-cull-GeRE-film/
├── film_desktop.py                # Frozen PhotoCullFilm.app entry point
├── photo_cull_film/
│   ├── version.py                 # Version (1.0-beta-GeRE) & pinned spektrafilm commit
│   ├── engine.py / session.py     # RAW decode, render dispatch, 1440P cache, export queue
│   ├── server.py / plugin.py      # 127.0.0.1 HTTP API (/api/view/sync) & Protocol v1.1 manifest
│   ├── stocks.py / presets.py     # 20 films, 8 papers, 34 built-in presets
│   ├── export.py / icc.py         # JPEG / 10-bit HEIF / HDR HEIF & ICC profile generation
│   └── accel/                     # Apple Silicon MLX Metal & photochemical acceleration
│       ├── chroma_nr.py           # Fused Metal luma-guided edge-preserving RAW chroma NR
│       ├── grain.py               # Pure silver-halide CMY density residual grain & dye clouds
│       ├── gpu_sim.py / mx_ops.py # Metal GPU pipeline matching spektrafilm math
│       ├── kernels.py             # Custom Metal & numba kernels (recursive Gaussian, Poisson)
│       ├── cpu_tiled.py           # Multiprocess exact float64 CPU fallback
│       ├── diffusion.py           # FFT optical diffusion filters
│       ├── apple_raw.py           # Core Image CIRAWFilter bridge
│       └── hw.py                  # Apple Silicon memory/pipeline profiling & cache control
├── web/                           # 5-language darkroom UI (index.html, viewer.html, app.js, i18n.js)
├── packaging/                     # PhotoCullFilm.app icon & PyInstaller spec
├── tools/                         # setup_env.py, build_mac_app.py, bench.py, export_selftest.py
├── tests/                         # 29 stub tests + 53 --real Metal/spektrafilm tests
├── LICENSE                        # GNU GPL v3.0
└── licenses/                      # Verbatim spektrafilm CC BY-SA 4.0 license & CITATION.cff
```

---

## Licensing & GPLv3 Boundary

- **This Repository**: Licensed under **GNU General Public License v3.0 or later** ([LICENSE](LICENSE)).
- **`spektrafilm` Code**: GNU GPL v3.0 (`© Andrea Volpato`, https://github.com/andreavolpato/spektrafilm). Installed from upstream; not vendored in this source repository.
- **`spektrafilm` Profiles & LUTs**: **CC BY-SA 4.0** ([licenses/SPEKTRAFILM_LICENSE.txt](licenses/SPEKTRAFILM_LICENSE.txt), unmodified).
- **MLX (`ml-explore/mlx`)**: MIT License (`© Apple`), compatible with GPLv3.
- **Relationship with `PhotocullGeRE` (`Photo-cull-GeRE`)**: `PhotocullGeRE` is a separate proprietary application by the same author. Both programs run in isolated processes with independent environments and communicate strictly via local HTTP and Protocol v1.1 (`Mere Aggregation` when bundled side-by-side).
