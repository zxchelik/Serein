# Serein Audio Fork (`FORK_README.md`)

Персональный «мягкий форк» нативного Rust-клиента Discord **[ViceVerse-cz/Serein](https://github.com/ViceVerse-cz/Serein)** для macOS (Apple Silicon), решающий три проблемы звука в Discord без виртуальных аудиодрайверов (`BlackHole`):

1. **Демка «Весь экран» со звуком без эха** — встроенный `ScreenCaptureKit` (`with_excludes_current_process_audio(true)`) и отсутствие внешнего процесса-посредника.
2. **Чужие демки не шумодавятся** — входящий шумодав работает строго на отдельных голосовых треках (`mixer.rs`), а звук чужих стримов (`stream_audio_receive.rs` / `stream_playout.rs`) идёт нетронутым в стерео.
3. **Убирание эха от динамиков собеседника (Far-End AEC3)** — когда у собеседника играют колонки во время её демки экрана, чистый цифровой звук её демки подаётся как референс в выделенный WebRTC AEC3 (`sonora`) именно на её голосовой трек, вырезая дубль демки из её микрофона.
4. **Интеграция `fast-dpdfnet` (DPDFNet 48 kHz HR / 16 kHz Baseline)** — рядом со встроенным чистым Rust `DeepFilterNet3`, для микрофона и выборочно по правому клику на конкретного собеседника (по умолчанию входящий шумодав выключен ради экономии CPU/батареи).
5. **Смена источника и качества демки на лету на macOS** — переключение окна/экрана и разрешения/FPS во время активного стрима без его выключения (в upstream уже реализовано для Windows, в нашем форке включаем для macOS через горячую замену `SCStream`).

Подробная архитектура и контракты: **[SPEC.md](SPEC.md)**  
План разработки по этапам: **[ROADMAP.md](ROADMAP.md)**  
Правила для AI-агентов (мягкий форк): **[AGENTS.override.md](AGENTS.override.md)**

---

## Ветки и синхронизация с upstream Serein

Чтобы обновления оригинального `ViceVerse-cz/Serein` подтягивались без боли:
- `upstream` → `https://github.com/ViceVerse-cz/Serein.git`
- `origin` → `git@github.com:zxchelik/Serein.git`
- Ветка `main` — **чистое зеркало** `upstream/main` (в неё напрямую не коммитим).
- Ветка `fork` — наша рабочая ветка с патчами.

### Первый пуш на GitHub
1. Создай форк `https://github.com/ViceVerse-cz/Serein` в аккаунте `zxchelik` (кнопка **Fork** на GitHub, или выполни `gh auth login && gh repo fork ViceVerse-cz/Serein --clone=false`).
2. Запушь ветки:
   ```bash
   git push -u origin main
   git push -u origin fork
   ```

### Обновление до новой версии Serein
Когда выходит новая версия `ViceVerse-cz/Serein`:
```bash
./scripts/sync_upstream.sh          # rebase fork на свежий upstream/main (по умолчанию)
./scripts/sync_upstream.sh --merge  # или merge вместо rebase, если не хочешь force-push
```

---

## Быстрый старт (стоковый релиз vs сборка форка)

- **Стоковый Serein для проверки (M0):** уже установлен в `/Applications/Serein.app`.
- **Сборка форка из исходников (M1+):**
  ```bash
  # Установка Rust (если ещё не установлен)
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  # Rustup автоматически подхватит версию 1.100.1 из rust-toolchain.toml

  cargo xtask check
  cargo run --locked
  cargo xtask package
  ```

> **Дисклеймер:** как и оригинальный Serein, это неофициальный клиент Discord. Использование сторонних клиентов формально нарушает Discord Terms of Service.
