# Serein Audio Fork — Technical Specification (`SPEC.md`)

> **Base repository:** [ViceVerse-cz/Serein](https://github.com/ViceVerse-cz/Serein) (native Rust + `egui`/`wgpu` Discord client)  
> **Fork branch:** `fork` (tracks `upstream/main` via soft-fork rebase/merge)  
> **Target platform (primary):** macOS Apple Silicon (ARM64, macOS 14+), portable to Linux/Windows where supported by upstream.

---

## 1. Problem Statement & Goals

Using external virtual audio devices (`BlackHole 2ch` / `BlackHole 16ch`) with the official Discord client on macOS hits three structural limitations that can only be solved cleanly inside the client audio graph:

1. **Self-echo during Entire-Screen Share («Весь экран»):**
   External processors play Discord audio from a separate OS process; macOS `ScreenCaptureKit` only excludes Discord's own process, looping friends' voices back into the screen share.
   - **Solution in Serein:** Upstream Serein already plays all audio from its own process and uses `SCStreamConfiguration::with_excludes_current_process_audio(true)` in `crates/discord-voice/src/screen/capture_macos.rs:484-490`. **No BlackHole required.**

2. **Watched Screen-Share Audio Destroyed by Speech Denoiser:**
   External routing mixes call voices and watched Go Live streams into one output device; speech denoisers (`DPDFNet`) treat stream music/game audio as noise and suppress it.
   - **Solution in this fork:** Upstream Serein keeps remote participant voice mixing (`crates/discord-voice/src/mixer.rs`) completely separate from watched stream audio (`crates/discord-voice/src/stream_audio_receive.rs` + `stream_playout.rs`). Our incoming speech denoiser runs **exclusively on per-user voice tracks inside the mixer**, never touching `stream_playout`.

3. **Echo of Remote Participant's Own Screen Share / Speakers Through Their Mic:**
   When a participant listens on speakers and shares a video/game/browser screen, their Discord client's AEC does not cancel their own local app audio, so their microphone picks up their speakers and transmits a delayed, tinny duplicate of their own stream alongside the clean Go Live stereo audio track.
   - **Solution in this fork:** Inside `crates/discord-voice/src/transport.rs:762-763`, both the clean digital stream audio (tagged by `user: u64`) and that participant's isolated voice PCM (`Speaker.user`) are available in the same audio worker loop. We run a **per-user Far-End AEC3** (`sonora`, already in `discord-voice`) using that participant's stream audio (+ optionally local outgoing mic) as the render reference and their voice track as capture, with causal delay alignment so the reference always precedes the mic bleed.

4. **Superior Speech Denoising (`fast-dpdfnet` / DPDFNet):**
   Upstream Serein embeds pure-Rust `DeepFilterNet3` (`crates/deepfilternet/`). We add **`DPDFNet`** (`dpdfnet2_48khz_hr` 48 kHz + `dpdfnet_baseline` 16 kHz optimized via `suyash-singh101/fast-dpdfnet`) as a selectable denoiser alongside `DeepFilterNet3` for both outgoing microphone and opt-in per-user incoming voices (stronger suppression of competing background voices).

5. **Live Screen-Share Source & Quality Switching on macOS (Without Stopping the Stream):**
   Upstream Serein already implements live reconfiguration (`Request::Reconfigure`, `ScreenUi::show_live_settings`, `Worker::reconfigure`, `ScreenEncoder::prepare_live_change`) — but currently gates both the UI gear button (`crates/ui/src/voice.rs:5739`) and worker channel (`crates/discord-voice/src/screen.rs:377`) to `#[cfg(target_os = "windows")]`, and disables macOS system picker switching via `config.set_allows_changing_selected_content(false)` (`crates/discord-voice/src/screen/capture_macos.rs:152`).
   - **Solution in this fork:** Enable `set_allows_changing_selected_content(true)` + live `SCStream::update_content_filter(...)` (for macOS system picker / menu bar purple icon switching) and/or wire `Worker::reconfigure` + the UI gear button on macOS (`#[cfg(any(target_os = "windows", target_os = "macos"))]`), bumping `audio_epoch` & forcing a keyframe without ending the Go Live session.

---

## 2. Soft-Fork Architecture & Minimal Upstream Surface

To keep syncing with future `ViceVerse-cz/Serein` releases effortless, **>90% of fork code lives in brand-new files/crates** that upstream does not touch:

### New Fork-Owned Files (Zero Upstream Conflicts)
- `SPEC.md`, `ROADMAP.md`, `FORK_README.md`, `AGENTS.override.md`
- `scripts/sync_upstream.sh`
- `crates/dpdfnet/` — standalone workspace crate implementing `DpdfNet` 48 kHz / 16 kHz T=1 streaming ONNX denoiser (Vorbis STFT/OLA + stateful 48↔16 kHz resampler, bounded allocations, zero audio-callback locks).
- `crates/discord-voice/src/incoming_dsp.rs` — per-user incoming DSP pipeline:
  - Per-user denoiser state (`Off` | `DpdfNet48k` | `DpdfNet16k` | `DeepFilterNet3`)
  - Per-user Far-End AEC3 (`sonora::AudioProcessing` with `EchoCanceller`) fed by:
    - Reference channel 1: mono downmix of watched screen-share audio owned by the same `user_id` (extracted pre-limiter / pre-mute from `stream_audio_receive` / `stream_playout`)
    - Reference channel 2 (optional toggle): local outgoing mic PCM (delayed to match voice RTT)
    - Causal alignment ring buffer on the remote speaker's voice track (configurable 0–200 ms, default 80 ms when Far-End Stream AEC is active) so the stream reference reliably leads the microphone bleed even when video-sync jitter buffering delays Go Live audio relative to voice.
    - Optional post-AEC denoiser pass (`DPDFNet` / `DeepFilterNet3`) to suppress residual nonlinear speaker reverb.

### Minimal Upstream Hook Points (Wrapped with `// [serein-audio-fork]`)
1. `Cargo.toml` — register `crates/dpdfnet` in workspace members & workspace dependencies.
2. `crates/model/src/voice_settings.rs` — add `NoiseSuppression::DpdfNet48k` and `NoiseSuppression::DpdfNet16k`, plus `UserAudioProcessing` struct (`suppression: Option<IncomingSuppression>`, `far_end_aec: bool`, `aec_align_ms: u16`) and global default `incoming_suppression: IncomingSuppression` (default `Off`).
3. `crates/local-store/src/lib.rs` — persist bounded per-user `user_audio_processing: Vec<(u64, UserAudioProcessing)>` (max 64 entries, mirroring `user_volumes` at `crates/local-store/src/lib.rs:162`).
4. `crates/discord-voice/src/audio/echo.rs` — hook `DpdfNet` into outgoing microphone `Echo::configure` / processing loop alongside `DeepFilterNet`.
5. `crates/discord-voice/src/mixer.rs` & `crates/discord-voice/src/transport.rs` (`~line 762-763`) — pass per-user settings, watched stream reference audio (by `user_id`), and optional local mic reference into `incoming_dsp::IncomingDsp` before voice tracks are summed in `Mixer::pop_with_volumes`. Leave `stream_playout` output completely untouched!
6. `crates/ui/src/voice.rs` & `crates/ui/src/lib.rs` — add:
   - Right-click participant context menu items (next to `User volume`):
     - **Incoming Denoise:** `Default (Off)` / `Off` / `DPDFNet 48k` / `DPDFNet 16k` / `DeepFilterNet3`
     - **Cancel Stream/Speaker Echo (Far-End AEC):** checkbox + optional alignment slider (`40–160 ms`)
   - Audio settings dropdown additions: `DPDFNet 48k HR` & `DPDFNet 16k Baseline` for microphone, plus global `Incoming voice denoise` default (default `Off`).
   - Enable live stream settings gear button on macOS (`crates/ui/src/voice.rs:5739`).
7. `crates/discord-voice/src/screen.rs` & `crates/discord-voice/src/screen/capture_macos.rs` — enable `Worker::reconfigure` on macOS so display/window source and resolution/FPS can be hot-swapped without ending the Go Live session.

---

## 3. Data Flow Diagram

```text
                        ┌──────────────────────────────────────────────┐
                        │               Serein Fork Process            │
                        │  (macOS ScreenCaptureKit excludes this PID)  │
                        └──────────────────────────────────────────────┘

[Physical Mic] ──► Echo (AEC3 + DPDFNet / DeepFilterNet3 + AGC) ──► Opus ──► Discord SFU
                        │
                        └─(optional ref)───────────────────┐
                                                           ▼
[Discord SFU: Remote Voice (user U)] ──► Opus ──► [Causal Align Buffer] ──► [Per-User Far-End AEC3]
                                                                                   ▲
[Discord SFU: Watched Stream (user U)] ─► Opus ─┬─(clean stereo, UNTOUCHED)────┐   │
                                                └─(mono downmix ref)───────────┴───┘
                                                                                   │
                                                                                   ▼
                                                                      [Per-User Denoiser*]
                                                                   (Off / DPDFNet / DFN3)
                                                                                   │
                                                                                   ▼
                                                   [Voice Mixer + Stream Mix] ─► [Limiter] ─► [AirPods / Speakers]

* Incoming denoiser is OFF by default globally; enabled per-user via right-click (or global setting).
* Watched stream playback NEVER enters any speech denoiser.
```

---

## 4. Technical Contracts & Invariants

1. **Real-Time Audio Safety (Upstream Invariant):**
   - Never run ONNX inference, AEC3, or heap allocations inside CPAL audio callbacks. All DSP runs on the voice worker thread (20 ms = 2 × 10 ms hops at 48 kHz).
   - Maintain `#![deny(unsafe_code)]` inside `crates/discord-voice`. Any FFI required by `ort` lives strictly inside `crates/dpdfnet`.
2. **Bounded Resources (Upstream Invariant):**
   - Per-user DSP states capped by `MAX_PARTICIPANTS` and lazy-allocated **only** for users with active incoming denoise or Far-End AEC enabled (0 MB / 0% CPU overhead for untouched users).
   - Persisted `user_audio_processing` bounded to `<= 64` entries (LRU/FIFO eviction matching `user_volumes`).
   - Alignment ring buffers bounded to fixed size (max 250 ms = 12,000 `f32` samples = 48 KB per active Far-End AEC user).
3. **Model Packaging & Graceful Fallback:**
   - Optimized FP32 ONNX models (`dpdfnet2_48khz_hr_t1_fp32.onnx`, `dpdfnet_baseline_t1_fp32.onnx`) loaded from app bundle resources (`Serein.app/Contents/Resources/models/`) or `SEREIN_DPDFNET_MODELS_DIR` / `~/.local/share/serein/models/`.
   - If a `.onnx` file is missing or fails to load, gracefully fall back to built-in `DeepFilterNet3` and surface a non-fatal status warning (never crash the voice worker).
4. **Performance Budgets (Apple Silicon):**
   - Idle with incoming denoise OFF: identical to stock Serein (~8% CPU, ~130 MB RAM).
   - Outgoing mic `DPDFNet 48k HR`: `<= 2.0 ms` per 10 ms hop (`<= 20%` of one core).
   - Per active Far-End AEC3 user: `<= 0.5 ms` per 10 ms hop (`sonora` pure Rust).
   - Per active incoming `DPDFNet 48k HR` user: `<= 2.0 ms` per 10 ms hop.

---

## 5. Verification & Acceptance Criteria

- **Synthetic DSP tests (offline, deterministic, CI-safe):**
  - `crates/dpdfnet`: COLA unity reconstruction, exact frame lengths, `> 20 dB` white noise attenuation on both 48 kHz HR and 16 kHz Baseline (with 48↔16 kHz stateful resampling), NaN/Inf sanitization, `reset()` determinism.
  - `incoming_dsp.rs`:
    - Synthetic **stream-bleed echo test**: generate speech `S(t)` + stereo music `M(t)`; synthesize polluted mic `Y(t) = S(t) + 0.4 * h * M(t - Δ)` with delays `Δ ∈ {-40 ms, 0 ms, +40 ms, +100 ms}`; verify Far-End AEC3 reduces echo energy `ERLE >= 12 dB` while preserving speech `S(t)` and leaving stereo `M(t)` completely unaltered!
    - Verify `stream_playout` output is bit-for-bit identical whether incoming denoise is `Off` or `DpdfNet48k`.
  - Persistence round-trip tests in `crates/local-store` and UI state tests in `crates/ui`.
  - Full upstream gate: `cargo xtask check` (format, clippy, workspace tests).
- **Live manual validation (owner-gated):**
  - Stock Serein smoke test (M0): login, voice channel, macOS Entire-Screen share with audio, zero echo.
  - Fork live test: watch friend's screen share while she uses speakers; toggle «Cancel Stream/Speaker Echo» on her user → verify duplicate stream echo disappears from her mic while her voice and stereo stream remain clean.
