# Fork Agent Guide (`AGENTS.override.md`)

This repository is a **soft fork** of [ViceVerse-cz/Serein](https://github.com/ViceVerse-cz/Serein).
Read upstream [AGENTS.md](AGENTS.md) **first** — all upstream product, security, localization, bounded-resource, and testing invariants remain mandatory.

This file adds fork-specific rules designed to keep rebasing/merging `upstream/main` fast and conflict-free.

---

## Soft-Fork Discipline (Mandatory)

1. **Never edit upstream `README.md` or `AGENTS.md`:**
   Keep all fork documentation in `FORK_README.md`, `SPEC.md`, `ROADMAP.md`, and `AGENTS.override.md`.
2. **Isolate new logic into new crates/files:**
   - DPDFNet ONNX runtime & DSP belongs strictly in `crates/dpdfnet/`.
   - Per-user incoming denoiser & Far-End AEC3 belongs strictly in `crates/discord-voice/src/incoming_dsp.rs`.
3. **Minimize upstream diffs:**
   - Keep hooks in upstream files (`Cargo.toml`, `voice_settings.rs`, `local-store/src/lib.rs`, `audio/echo.rs`, `mixer.rs`, `transport.rs`, `ui/src/voice.rs`) as small and self-contained as possible.
   - Wrap every non-trivial insertion in an upstream file with `// [serein-audio-fork] begin` / `// [serein-audio-fork] end` (or single-line `// [serein-audio-fork]`).
   - **Never reformat, rename, or refactor unrelated upstream code** in touched files.
4. **Branch hygiene:**
   - Never commit directly to `main` (`main` must remain a clean fast-forward mirror of `upstream/main`).
   - All fork commits go on `fork` (or short-lived feature branches merged into `fork`), grouped cleanly by milestone (`M1`, `M2`, `M3`, `M4`, `M5`).

---

## Audio & Safety Invariants

1. **Respect `#![deny(unsafe_code)]` in `crates/discord-voice`:**
   Do not weaken lints in `crates/discord-voice/Cargo.toml`. Any `ort` / FFI boundary must stay encapsulated inside `crates/dpdfnet`.
2. **Zero blocking work in CPAL callbacks:**
   All DPDFNet inference, `DeepFilterNet3`, and `sonora` Far-End AEC3 processing must execute on the voice worker thread (never inside CPAL capture/playback callbacks or UI rendering frames).
3. **Never denoise watched screen-share audio:**
   `stream_playout` stereo audio must bypass all speech denoisers; it may only be tapped as a read-only mono reference for Far-End AEC3 on the matching speaker's voice track.
4. **Lazy allocation & bounded memory:**
   - Default incoming per-user processing is `Off` (0 allocated denoisers/AEC instances for idle users).
   - Persisted per-user settings (`user_audio_processing`) must be bounded (`<= 64` entries) matching `user_volumes`.
   - Alignment ring buffers must have fixed compile-time maximum capacity.
5. **Graceful model fallback:**
   Missing or corrupt `.onnx` model files must never panic or break calls; fall back cleanly to built-in `DeepFilterNet3` or `Off` with a clear non-fatal diagnostic message.

---

## Required Verification Before Merging Fork Changes

- Read [SPEC.md](SPEC.md) and [ROADMAP.md](ROADMAP.md) before modifying voice/UI contracts.
- Run targeted crate tests (`cargo test -p dpdfnet`, `cargo test -p discord-voice`, `cargo test -p local-store`, `cargo test -p ui`).
- Run upstream verification gates (`cargo xtask check`) before committing milestone work.
- Use synthetic offline audio fixtures for all automated tests (never access live Discord tokens or physical mics in automated tests).
