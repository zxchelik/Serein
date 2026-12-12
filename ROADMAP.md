# Serein Audio Fork — Roadmap (`ROADMAP.md`)

## M0 — Stock Serein Validation & Fork Bootstrap (Current)
- [x] Install stock macOS ARM64 release (`/Applications/Serein.app`, `v1.0.0-nightly.20261210.125`).
- [x] Clone `ViceVerse-cz/Serein` into `/Users/misha/Projects/serein-custom` with `upstream` + `origin` remotes and `fork` branch.
- [x] Write `SPEC.md`, `ROADMAP.md`, `FORK_README.md`, `AGENTS.override.md`, and `scripts/sync_upstream.sh`.
- [x] Push fork to GitHub (`zxchelik/Serein`) once `gh auth login` / GitHub Fork is created.
- [ ] **Owner live check on stock Serein.app:**
  - Verify login, DMs/servers, voice channel audio quality (built-in `DeepFilterNet3` + `sonora` AEC3).
  - Verify macOS **Entire Screen («Весь экран»)** share with audio has **zero echo** without BlackHole.
  - Confirm stock Serein is comfortable enough as a daily driver before investing in Rust build + custom patches.

## M1A — Rust Toolchain & macOS Live Stream Source Switch *(Low-Token Sprint 1)*
- [x] Install pinned Rust toolchain (`rustup`, channel `1.100.1` from `rust-toolchain.toml`, `rustfmt`, `clippy`) and warm local Cargo build cache.
- [x] Verify clean baseline build (`cargo check --locked` / `cargo test -p discord-voice`).
- [x] Enable **live screen-share source switching on macOS** without stopping the Go Live stream:
  - `crates/discord-voice/src/screen/capture_macos.rs` (`set_allows_changing_selected_content(true)` + live `SCStream::update_content_filter` / picker observer + audio/keyframe reset).
  - `crates/discord-voice/src/screen.rs` & `crates/ui/src/voice.rs` (wire live switch button on macOS).
- [x] Build & smoke-test macOS `.app` bundle (`cargo xtask package` or `cargo run --release`).

## M1B — `crates/dpdfnet` Crate & Outgoing Mic DPDFNet
- [x] Implement isolated workspace crate `crates/dpdfnet/`:
  - T=1 ONNX streaming engine (`ort`) supporting `dpdfnet2_48khz_hr_t1_fp32.onnx` (48 kHz) and `dpdfnet_baseline_t1_fp32.onnx` (16 kHz).
  - Vorbis STFT/OLA + click-free stateful 48↔16 kHz resampler.
  - Unit tests (attenuation, continuity, latency benchmark, graceful missing-model error).
- [x] Wire `NoiseSuppression::DpdfNet48k` & `NoiseSuppression::DpdfNet16k` into `crates/model/src/voice_settings.rs` and outgoing mic `crates/discord-voice/src/audio/echo.rs`.

## M2 — Per-User Incoming Voice Denoising (Isolated from Screen-Share Audio)
- [x] Create `crates/discord-voice/src/incoming_dsp.rs` managing lazy per-user DSP states (`Off` by default).
- [x] Hook `IncomingDsp` into `crates/discord-voice/src/mixer.rs` & `transport.rs` so **only voice tracks** are denoised while `stream_playout` (watched screen-share audio) passes through 100% untouched in stereo.
- [x] Add unit tests proving bit-exact pass-through of watched stream audio and real denoising on voice tracks.

## M3 — Far-End Stream & Speaker Echo Cancellation
- [x] Extract pre-limiter mono reference of watched stream audio (tagged by `owner: u64`) in `transport.rs` / `stream_playout.rs`.
- [x] Implement per-user **Far-End AEC3** (`sonora::AudioProcessing`) in `incoming_dsp.rs` with:
  - Causal alignment ring buffer on the remote speaker's voice track (default 80 ms, configurable 0–200 ms) to handle negative/positive jitter offsets between Go Live audio and voice packets.
  - Reference selection: watched stream audio owned by that user (+ optional local outgoing mic reference).
  - Optional post-AEC denoiser pass (`DPDFNet` / `DeepFilterNet3`) for residual speaker reverb.
- [x] Add synthetic echo-bleed regression tests (`ERLE >= 12 dB` across negative/zero/positive relative delays, double-talk preservation).

## M4 — UI Controls & Persistence
- [x] Add `UserAudioProcessing` persistence in `crates/local-store/src/lib.rs` (bounded `<= 64` entries, synced across restarts like `user_volumes`).
- [x] Add per-user right-click controls in `crates/ui/src/voice.rs` (next to `User volume`):
  - Incoming denoiser selector (`Default`, `Off`, `DPDFNet 48k`, `DPDFNet 16k`, `DeepFilterNet3`)
  - Toggle: **Cancel stream/speaker echo (Far-End AEC)** + alignment slider (`0–200 ms`)
- [x] Add `DPDFNet 48k HR` / `DPDFNet 16k Baseline` and global default `Incoming voice denoise` (default `Off`) to Voice Settings UI.

## M5 — macOS Packaging, Upstream Sync Automation & Release
- [x] Bundle optimized `.onnx` models into `Serein.app/Contents/Resources/models/` via `cargo xtask package`.
- [ ] Verify end-to-end live Discord call (mic DPDFNet + Entire-Screen share without echo + watching friend's screen share with speaker echo cancelled).
- [ ] Optional: add `.github/workflows/fork-macos.yml` to build `Serein-Custom-macOS-ARM64.zip` automatically after each upstream sync.
- [ ] Optionally disable the external `fast-dpdfnet-discord` LaunchAgent once Serein Custom replaces it for Discord.
