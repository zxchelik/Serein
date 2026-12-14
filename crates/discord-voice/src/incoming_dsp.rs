//! Per-user incoming voice DSP pipeline (lazy-allocated, isolated from watched stream audio).
//!
//! Runs exclusively on remote participants' decoded voice frames inside `Mixer` on the voice
//! worker thread. Watched Go Live stream audio (`stream_playout`) never enters any denoiser;
//! it is tapped only as a read-only mono reference for per-user Far-End AEC3.

use crate::{Frame, crypto::MAX_PARTICIPANTS};
use deepfilternet::DeepFilterNet;
use dpdfnet::{DpdfModel, DpdfNet};
use model::voice_settings::{IncomingSuppression, UserAudioProcessing};
use sonora::{AudioProcessing, Config, StreamConfig, config::EchoCanceller};

/// 10 ms hop at 48 kHz (each 20 ms voice frame contains two hops).
const HOP: usize = 480;
/// Maximum voice alignment delay added only when a watched stream arrives behind voice (200 ms).
const MAX_VOICE_ALIGN_MS: u16 = 200;
const MAX_VOICE_ALIGN_SAMPLES: usize = MAX_VOICE_ALIGN_MS as usize * 48;
/// Reference history for watched stream auto-alignment: 500 ms at 48 kHz (96 KB, lazy).
const STREAM_RING: usize = 24_000;
/// Local microphone history for self-echo auto-alignment: ~1.36 s at 48 kHz (256 KB, lazy).
const LOCAL_RING: usize = 65_536;

/// Envelope correlation window: 100 hops of 10 ms = 1.0 s for fast (~1 s) lock and re-lock.
const ENV_WINDOW: usize = 100;
/// Self-echo search range: 40 ms .. 1.2 s round-trip lag.
const SELF_MIN_LAG: usize = 4;
const SELF_MAX_LAG: usize = 120;
/// Stream-echo bidirectional search range: -160 ms (stream lags voice) .. +400 ms (stream leads).
const STREAM_MAX_NEG_LAG: usize = 16;
const STREAM_MAX_POS_LAG: usize = 40;
const ENV_LEN: usize = ENV_WINDOW + SELF_MAX_LAG + 1;
/// Reference leads the estimated echo by 40 ms so AEC3 sees a short causal acoustic tail.
const AEC_LEAD_HOPS: usize = 4;
/// Run lag estimation every 15 ticks (300 ms); 2 agreeing estimates confirm within ~0.6 s.
const ESTIMATE_EVERY: u32 = 15;
const MIN_CORRELATION: f32 = 0.45;
/// Consecutive weak-correlation windows with active audio before releasing a stale lock (~2.4 s).
const STALE_WINDOWS_LIMIT: u8 = 8;
/// Silence ticks without stream audio before releasing any non-causal voice delay (0.5 s).
const NO_STREAM_RESET_TICKS: u16 = 25;
/// Keep recording the local reference for 2 s after the last user that needed it.
const LOCAL_KEEPALIVE_TICKS: u16 = 100;

/// Bounded causal delay ring buffer for aligning a remote participant's voice track behind
/// their watched Go Live stream reference only when non-causal stream lag is detected.
struct DelayLine {
	buffer: Box<[f32; MAX_VOICE_ALIGN_SAMPLES]>,
	write: usize,
	delay_samples: usize,
}

impl DelayLine {
	fn new() -> Self {
		Self {
			buffer: Box::new([0.0; MAX_VOICE_ALIGN_SAMPLES]),
			write: 0,
			delay_samples: 0,
		}
	}

	fn delay_ms(&self) -> u16 {
		(self.delay_samples / 48) as u16
	}

	fn set_delay_ms(&mut self, align_ms: u16) -> bool {
		let clamped = usize::from(align_ms.min(MAX_VOICE_ALIGN_MS)) * 48;
		if clamped != self.delay_samples {
			self.buffer.fill(0.0);
			self.write = 0;
			self.delay_samples = clamped;
			true
		} else {
			false
		}
	}

	fn reset(&mut self) {
		self.buffer.fill(0.0);
		self.write = 0;
		self.delay_samples = 0;
	}

	fn process_frame(&mut self, frame: &mut Frame) {
		let delay = self.delay_samples;
		if delay == 0 {
			return;
		}
		for sample in frame.iter_mut() {
			let input = *sample;
			let read = (self.write + MAX_VOICE_ALIGN_SAMPLES - delay) % MAX_VOICE_ALIGN_SAMPLES;
			*sample = self.buffer[read];
			self.buffer[self.write] = input;
			self.write = (self.write + 1) % MAX_VOICE_ALIGN_SAMPLES;
		}
	}
}

/// Thin wrapper around a mono 48 kHz WebRTC AEC3 instance.
struct AecCore {
	processor: AudioProcessing,
}

impl AecCore {
	fn new() -> Self {
		let processor = AudioProcessing::builder()
			.config(Config {
				echo_canceller: Some(EchoCanceller::default()),
				..Default::default()
			})
			.capture_config(StreamConfig::new(48_000, 1))
			.render_config(StreamConfig::new(48_000, 1))
			.build();
		Self { processor }
	}

	fn reset(&mut self) {
		let config = StreamConfig::new(48_000, 1);
		self.processor.initialize(config, config, config, config);
	}

	fn process_frame(&mut self, voice: &mut Frame, reference: &Frame) {
		let mut render_out = [0.0_f32; HOP];
		let mut capture_out = [0.0_f32; HOP];
		for (ref_hop, voice_hop) in reference
			.as_chunks::<HOP>()
			.0
			.iter()
			.zip(voice.as_chunks_mut::<HOP>().0.iter_mut())
		{
			let _ = self
				.processor
				.process_render_f32(&[ref_hop], &mut [&mut render_out]);
			let _ = self.processor.set_stream_delay_ms(0);
			if self
				.processor
				.process_capture_f32(&[voice_hop], &mut [&mut capture_out])
				.is_ok()
			{
				voice_hop.copy_from_slice(&capture_out);
			}
		}
	}
}

/// Fixed 10 ms RMS envelope history.
struct EnvRing {
	values: [f32; ENV_LEN],
	head: usize,
	filled: usize,
}

impl EnvRing {
	fn new() -> Self {
		Self {
			values: [0.0; ENV_LEN],
			head: 0,
			filled: 0,
		}
	}

	fn clear(&mut self) {
		self.values.fill(0.0);
		self.head = 0;
		self.filled = 0;
	}

	fn push(&mut self, value: f32) {
		self.values[self.head] = value;
		self.head = (self.head + 1) % ENV_LEN;
		self.filled = (self.filled + 1).min(ENV_LEN);
	}

	/// Value `age` hops ago (`0` is the newest).
	fn age(&self, age: usize) -> f32 {
		self.values[(self.head + ENV_LEN - 1 - age) % ENV_LEN]
	}

	fn push_frame(&mut self, frame: &Frame) {
		for hop in frame.as_chunks::<HOP>().0 {
			let energy: f32 = hop
				.iter()
				.filter(|sample| sample.is_finite())
				.map(|sample| sample * sample)
				.sum();
			self.push((energy / HOP as f32).sqrt());
		}
	}
}

/// Computes normalized cross-correlation between `a` (starting at `a_offset`) and `b`
/// (starting at `b_offset`) over `ENV_WINDOW` hops. Returns `None` if either window lacks
/// enough energy/variance.
fn envelope_correlation(a: &EnvRing, a_offset: usize, b: &EnvRing, b_offset: usize) -> Option<f32> {
	let n = ENV_WINDOW as f32;
	let (mut sum_a, mut sum_a2) = (0.0_f32, 0.0_f32);
	let (mut sum_b, mut sum_b2) = (0.0_f32, 0.0_f32);
	let mut sum_ab = 0.0_f32;
	for age in 0..ENV_WINDOW {
		let va = a.age(age + a_offset);
		let vb = b.age(age + b_offset);
		sum_a += va;
		sum_a2 += va * va;
		sum_b += vb;
		sum_b2 += vb * vb;
		sum_ab += va * vb;
	}
	let mean_a = sum_a / n;
	let mean_b = sum_b / n;
	let var_a = sum_a2 / n - mean_a * mean_a;
	let var_b = sum_b2 / n - mean_b * mean_b;
	if mean_a < 3e-4 || mean_b < 3e-4 || var_a < 1e-9 || var_b < 1e-9 {
		return None;
	}
	Some((sum_ab / n - mean_a * mean_b) / (var_a * var_b).sqrt())
}

/// Bounded PCM + envelope history ring buffer for render references.
struct PcmRefRing {
	pcm: Box<[f32]>,
	write: usize,
	env: EnvRing,
	tick: u64,
}

impl PcmRefRing {
	fn new(capacity: usize) -> Self {
		Self {
			pcm: vec![0.0; capacity].into_boxed_slice(),
			write: 0,
			env: EnvRing::new(),
			tick: 0,
		}
	}

	fn clear(&mut self) {
		self.pcm.fill(0.0);
		self.write = 0;
		self.env.clear();
		self.tick = 0;
	}

	fn push(&mut self, frame: Option<&Frame>) {
		let silence = [0.0_f32; 960];
		let frame = frame.unwrap_or(&silence);
		let cap = self.pcm.len();
		for &sample in frame {
			self.pcm[self.write] = if sample.is_finite() {
				sample.clamp(-1.0, 1.0)
			} else {
				0.0
			};
			self.write = (self.write + 1) % cap;
		}
		self.env.push_frame(frame);
		self.tick += 1;
	}

	/// One frame ending `delay` samples before now.
	fn read_delayed(&self, dst: &mut Frame, delay: usize) -> bool {
		let cap = self.pcm.len();
		if delay + dst.len() > cap {
			return false;
		}
		let start = (self.write + cap - delay - dst.len()) % cap;
		for (index, slot) in dst.iter_mut().enumerate() {
			*slot = self.pcm[(start + index) % cap];
		}
		true
	}
}

/// Per-user auto-aligned Far-End AEC3 cancelling a remote participant's own watched stream
/// audio bleeding from their speakers back into their microphone.
///
/// Zero voice delay by default: causal stream bleed (stream arrives before/with voice) delays
/// only the stream reference. Non-causal bleed (stream arrives behind voice, e.g. due to Go Live
/// buffering or lag spikes) automatically adds bounded voice delay (<= 200 ms) and releases it
/// back to 0 ms when the stream stops or the lag returns to causal.
struct StreamEcho {
	aec: AecCore,
	voice_delay: DelayLine,
	stream_ref: Box<PcmRefRing>,
	voice_env: Box<EnvRing>,
	/// Signed lag in 10 ms hops: `>= 0` means stream leads voice; `< 0` means stream lags voice.
	lag: Option<i32>,
	candidate: Option<i32>,
	calls: u32,
	weak_windows: u8,
	no_stream_ticks: u16,
}

impl StreamEcho {
	fn new() -> Self {
		Self {
			aec: AecCore::new(),
			voice_delay: DelayLine::new(),
			stream_ref: Box::new(PcmRefRing::new(STREAM_RING)),
			voice_env: Box::new(EnvRing::new()),
			lag: None,
			candidate: None,
			calls: 0,
			weak_windows: 0,
			no_stream_ticks: 0,
		}
	}

	fn reset(&mut self) {
		self.aec.reset();
		self.voice_delay.reset();
		self.stream_ref.clear();
		self.voice_env.clear();
		self.lag = None;
		self.candidate = None;
		self.calls = 0;
		self.weak_windows = 0;
		self.no_stream_ticks = 0;
	}

	/// Called when this participant currently has no watched stream audio.
	/// Leaves their voice untouched (0 ms delay) and resets stale stream state after a brief gap.
	fn on_no_stream(&mut self) {
		self.no_stream_ticks = self.no_stream_ticks.saturating_add(1);
		if self.no_stream_ticks >= NO_STREAM_RESET_TICKS
			&& (self.lag.is_some() || self.voice_delay.delay_ms() > 0 || self.voice_env.filled > 0)
		{
			self.reset();
		}
	}

	fn process(&mut self, voice: &mut Frame, reference: &Frame) {
		self.no_stream_ticks = 0;
		// Record un-delayed envelopes so lag estimation measures true relative offset without
		// feeding back our own DelayLine adjustment.
		self.stream_ref.push(Some(reference));
		self.voice_env.push_frame(voice);
		self.calls = self.calls.wrapping_add(1);
		if self.calls.is_multiple_of(ESTIMATE_EVERY) {
			self.update_lag();
		}

		let ref_delay_hops = match self.lag {
			Some(lag) if lag >= 0 => (lag as usize).saturating_sub(AEC_LEAD_HOPS),
			_ => 0,
		};
		let mut aligned_ref = [0.0_f32; 960];
		if !self
			.stream_ref
			.read_delayed(&mut aligned_ref, ref_delay_hops * HOP)
		{
			aligned_ref = *reference;
		}
		self.voice_delay.process_frame(voice);
		self.aec.process_frame(voice, &aligned_ref);
	}

	fn apply_lag(&mut self, new_lag: i32) {
		let voice_ms = if new_lag < 0 {
			let neg_hops = (-new_lag) as usize;
			(((neg_hops + AEC_LEAD_HOPS) * 10) as u16).min(MAX_VOICE_ALIGN_MS)
		} else {
			0
		};
		self.lag = Some(new_lag);
		self.voice_delay.set_delay_ms(voice_ms);
		self.aec.reset();
	}

	/// Bidirectional normalized envelope cross-correlation (`-160 ms .. +400 ms`).
	fn update_lag(&mut self) {
		if self.voice_env.filled < ENV_WINDOW || self.stream_ref.env.filled < ENV_WINDOW {
			return;
		}
		let max_pos = (self.stream_ref.env.filled - ENV_WINDOW).min(STREAM_MAX_POS_LAG);
		let max_neg = (self.voice_env.filled - ENV_WINDOW).min(STREAM_MAX_NEG_LAG);

		let mut saw_active = false;
		let mut best_pos: Option<(i32, f32)> = None;
		for lag in 0..=max_pos {
			if let Some(corr) = envelope_correlation(&self.voice_env, 0, &self.stream_ref.env, lag)
			{
				saw_active = true;
				if best_pos.is_none_or(|(_, best)| corr > best) {
					best_pos = Some((lag as i32, corr));
				}
			}
		}

		let mut best_neg: Option<(i32, f32)> = None;
		for neg in 1..=max_neg {
			if let Some(corr) = envelope_correlation(&self.voice_env, neg, &self.stream_ref.env, 0)
			{
				saw_active = true;
				if best_neg.is_none_or(|(_, best)| corr > best) {
					best_neg = Some((-(neg as i32), corr));
				}
			}
		}

		if !saw_active {
			return;
		}

		// Prefer causal (0 ms voice delay) on ties within 0.02 correlation.
		let best = match (best_pos, best_neg) {
			(Some((pl, pc)), Some((nl, nc))) => {
				if nc > pc + 0.02 {
					(nl, nc)
				} else {
					(pl, pc)
				}
			}
			(Some(pos), None) => pos,
			(None, Some(neg)) => neg,
			(None, None) => return,
		};

		if best.1 < MIN_CORRELATION {
			self.candidate = None;
			self.weak_windows = self.weak_windows.saturating_add(1);
			if self.weak_windows >= STALE_WINDOWS_LIMIT && self.lag.is_some() {
				self.lag = None;
				self.weak_windows = 0;
				self.voice_delay.set_delay_ms(0);
				self.aec.reset();
			}
			return;
		}

		self.weak_windows = 0;
		if self.candidate.is_some_and(|c| c.abs_diff(best.0) <= 2) {
			if self.lag.is_none_or(|lag| lag.abs_diff(best.0) > 1) {
				self.apply_lag(best.0);
			}
			self.candidate = None;
		} else {
			self.candidate = Some(best.0);
		}
	}
}

/// Per-user stage: estimates the round-trip echo lag of the local voice inside this participant's
/// audio, then runs AEC3 against the local transmitted voice delayed to that lag (0 ms added
/// delay to the remote voice).
struct SelfEcho {
	aec: AecCore,
	env: Box<EnvRing>,
	last_tick: u64,
	seen: bool,
	lag: Option<usize>,
	candidate: Option<usize>,
	calls: u32,
	weak_windows: u8,
}

impl SelfEcho {
	fn new() -> Self {
		Self {
			aec: AecCore::new(),
			env: Box::new(EnvRing::new()),
			last_tick: 0,
			seen: false,
			lag: None,
			candidate: None,
			calls: 0,
			weak_windows: 0,
		}
	}

	fn reset(&mut self) {
		self.aec.reset();
		self.env.clear();
		self.last_tick = 0;
		self.seen = false;
		self.lag = None;
		self.candidate = None;
		self.calls = 0;
		self.weak_windows = 0;
	}

	fn process(&mut self, voice: &mut Frame, local: &PcmRefRing) {
		if self.seen {
			let missed = local
				.tick
				.saturating_sub(self.last_tick)
				.saturating_sub(1)
				.min(ENV_LEN as u64 / 2);
			for _ in 0..missed * 2 {
				self.env.push(0.0);
			}
		}
		self.env.push_frame(voice);
		self.last_tick = local.tick;
		self.seen = true;
		self.calls = self.calls.wrapping_add(1);
		if self.calls.is_multiple_of(ESTIMATE_EVERY) {
			self.update_lag(&local.env);
		}
		if let Some(lag) = self.lag {
			let delay = lag.saturating_sub(AEC_LEAD_HOPS) * HOP;
			let mut reference = [0.0_f32; 960];
			if local.read_delayed(&mut reference, delay) {
				self.aec.process_frame(voice, &reference);
			}
		}
	}

	/// Normalised envelope cross-correlation; a lag is adopted after two agreeing estimates
	/// (~1 s) and softly released if correlation drops persistently while both sides are active.
	fn update_lag(&mut self, mic: &EnvRing) {
		if self.env.filled < ENV_WINDOW || mic.filled < ENV_WINDOW + SELF_MIN_LAG {
			return;
		}
		let max_lag = (mic.filled - ENV_WINDOW).min(SELF_MAX_LAG);
		let mut saw_active = false;
		let mut best = (0_usize, 0.0_f32);
		for lag in SELF_MIN_LAG..=max_lag {
			if let Some(corr) = envelope_correlation(&self.env, 0, mic, lag) {
				saw_active = true;
				if corr > best.1 {
					best = (lag, corr);
				}
			}
		}
		if !saw_active {
			return;
		}
		if best.1 < MIN_CORRELATION {
			self.candidate = None;
			self.weak_windows = self.weak_windows.saturating_add(1);
			if self.weak_windows >= STALE_WINDOWS_LIMIT && self.lag.is_some() {
				self.lag = None;
				self.weak_windows = 0;
				self.aec.reset();
			}
			return;
		}
		self.weak_windows = 0;
		if self.candidate.is_some_and(|c| c.abs_diff(best.0) <= 2) {
			if self.lag.is_none_or(|lag| lag.abs_diff(best.0) > 1) {
				self.lag = Some(best.0);
				self.aec.reset();
			}
			self.candidate = None;
		} else {
			self.candidate = Some(best.0);
		}
	}
}

enum DenoiserEngine {
	DeepFilterNet(Box<DeepFilterNet>),
	DpdfNet(Box<DpdfNet>),
}

impl DenoiserEngine {
	fn build(mode: IncomingSuppression) -> Option<Self> {
		match mode {
			IncomingSuppression::Off => None,
			IncomingSuppression::DeepFilterNet => {
				Some(Self::DeepFilterNet(Box::new(DeepFilterNet::new())))
			}
			IncomingSuppression::DpdfNet48k => match DpdfNet::load_default(DpdfModel::Hr48k) {
				Ok(engine) => Some(Self::DpdfNet(Box::new(engine))),
				Err(err) => {
					eprintln!(
						"[Serein voice] Incoming DPDFNet 48k unavailable ({err}); falling back to DeepFilterNet3"
					);
					Some(Self::DeepFilterNet(Box::new(DeepFilterNet::new())))
				}
			},
			IncomingSuppression::DpdfNet16k => {
				match DpdfNet::load_default(DpdfModel::Baseline16k) {
					Ok(engine) => Some(Self::DpdfNet(Box::new(engine))),
					Err(err) => {
						eprintln!(
							"[Serein voice] Incoming DPDFNet 16k unavailable ({err}); falling back to DeepFilterNet3"
						);
						Some(Self::DeepFilterNet(Box::new(DeepFilterNet::new())))
					}
				}
			}
		}
	}

	fn reset(&mut self) {
		match self {
			Self::DeepFilterNet(engine) => engine.reset(),
			Self::DpdfNet(engine) => engine.reset(),
		}
	}

	fn process_hop(&mut self, hop: &mut [f32; HOP]) {
		match self {
			Self::DeepFilterNet(engine) => engine.process(hop),
			Self::DpdfNet(engine) => engine.process(hop),
		}
	}
}

struct UserDsp {
	user: u64,
	requested_mode: IncomingSuppression,
	denoiser: Option<DenoiserEngine>,
	stream_echo: Option<StreamEcho>,
	self_echo: Option<SelfEcho>,
}

/// Manages lazy, bounded per-user incoming DSP instances (auto-aligned stream AEC3, self-echo
/// AEC3, and speech denoiser).
///
/// Untouched users (`Off`, `far_end_aec = false`, `self_echo_aec = false`) allocate zero DSP
/// state and incur zero CPU.
#[derive(Default)]
pub(crate) struct IncomingDsp {
	users: Vec<UserDsp>,
	local: Option<Box<PcmRefRing>>,
	local_ttl: u16,
}

impl IncomingDsp {
	/// Maximum active per-user DSP states (matches `Mixer`'s remote speaker cap).
	const MAX_USERS: usize = MAX_PARTICIPANTS - 1;

	pub(crate) fn remove(&mut self, user: u64) {
		self.users.retain(|entry| entry.user != user);
	}

	pub(crate) fn clear(&mut self) {
		for entry in &mut self.users {
			if let Some(stream) = &mut entry.stream_echo {
				stream.reset();
			}
			if let Some(echo) = &mut entry.self_echo {
				echo.reset();
			}
			if let Some(denoiser) = &mut entry.denoiser {
				denoiser.reset();
			}
		}
		self.local = None;
	}

	/// Record the frame the local user transmitted this tick (`None` when nothing was sent).
	pub(crate) fn push_local_reference(&mut self, frame: Option<&Frame>) {
		if self.local_ttl == 0 {
			self.local = None;
			return;
		}
		self.local_ttl -= 1;
		if let Some(local) = &mut self.local {
			local.push(frame);
		}
	}

	#[cfg(test)]
	pub(crate) fn active_count(&self) -> usize {
		self.users.len()
	}

	fn resolve_config(user: u64, overrides: &[(u64, UserAudioProcessing)]) -> UserAudioProcessing {
		overrides
			.iter()
			.take(64)
			.find(|(id, _)| *id == user && *id != 0)
			.map_or_else(UserAudioProcessing::default, |(_, cfg)| *cfg)
	}

	/// Build the mono render reference frame for `user` from active watched streams, or `None`
	/// when this participant is not currently streaming.
	fn collect_reference(user: u64, stream_refs: &[(u64, Frame)]) -> Option<Frame> {
		let mut reference = [0.0_f32; 960];
		let mut matched = false;
		for (owner, samples) in stream_refs {
			if *owner == user {
				matched = true;
				for (dst, &src) in reference.iter_mut().zip(samples) {
					if src.is_finite() {
						*dst += src;
					}
				}
			}
		}
		if !matched {
			return None;
		}
		for sample in &mut reference {
			*sample = sample.clamp(-1.0, 1.0);
		}
		Some(reference)
	}

	/// Process one 20 ms 48 kHz mono remote voice frame in place.
	///
	/// Order: auto-aligned stream AEC3 (only when streaming) → auto-aligned self-echo AEC3 →
	/// optional post-AEC speech denoiser.
	/// Returns `true` if any DSP stage was enabled for this user, or `false` if bypassed.
	pub(crate) fn process_user_frame(
		&mut self,
		user: u64,
		frame: &mut Frame,
		default_mode: IncomingSuppression,
		overrides: &[(u64, UserAudioProcessing)],
		stream_refs: &[(u64, Frame)],
	) -> bool {
		let cfg = Self::resolve_config(user, overrides);
		let mode = cfg.effective_suppression(default_mode);
		if mode == IncomingSuppression::Off && !cfg.far_end_aec && !cfg.self_echo_aec {
			self.remove(user);
			return false;
		}

		let index = if let Some(pos) = self.users.iter().position(|entry| entry.user == user) {
			let entry = &mut self.users[pos];
			if entry.requested_mode != mode {
				entry.requested_mode = mode;
				entry.denoiser = DenoiserEngine::build(mode);
			}
			if cfg.far_end_aec {
				if entry.stream_echo.is_none() {
					entry.stream_echo = Some(StreamEcho::new());
				}
			} else {
				entry.stream_echo = None;
			}
			if cfg.self_echo_aec {
				if entry.self_echo.is_none() {
					entry.self_echo = Some(SelfEcho::new());
				}
			} else {
				entry.self_echo = None;
			}
			pos
		} else {
			if self.users.len() >= Self::MAX_USERS {
				return false;
			}
			self.users.push(UserDsp {
				user,
				requested_mode: mode,
				denoiser: DenoiserEngine::build(mode),
				stream_echo: cfg.far_end_aec.then(StreamEcho::new),
				self_echo: cfg.self_echo_aec.then(SelfEcho::new),
			});
			self.users.len() - 1
		};

		for sample in frame.iter_mut() {
			*sample = if sample.is_finite() {
				sample.clamp(-1.0, 1.0)
			} else {
				0.0
			};
		}

		let entry = &mut self.users[index];
		if let Some(stream_echo) = &mut entry.stream_echo {
			if let Some(reference) = Self::collect_reference(user, stream_refs) {
				stream_echo.process(frame, &reference);
			} else {
				stream_echo.on_no_stream();
			}
		}
		if let Some(echo) = &mut entry.self_echo {
			self.local_ttl = LOCAL_KEEPALIVE_TICKS;
			let local = self
				.local
				.get_or_insert_with(|| Box::new(PcmRefRing::new(LOCAL_RING)));
			echo.process(frame, local);
		}

		if let Some(denoiser) = &mut entry.denoiser {
			for hop in frame.as_chunks_mut::<HOP>().0 {
				for sample in hop.iter_mut() {
					*sample = if sample.is_finite() {
						sample.clamp(-1.0, 1.0)
					} else {
						0.0
					};
				}
				denoiser.process_hop(hop);
				for sample in hop.iter_mut() {
					*sample = if sample.is_finite() {
						sample.clamp(-1.0, 1.0)
					} else {
						0.0
					};
				}
			}
		} else {
			for sample in frame.iter_mut() {
				*sample = if sample.is_finite() {
					sample.clamp(-1.0, 1.0)
				} else {
					0.0
				};
			}
		}
		true
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{PlaybackFrame, mixer::Mixer};
	use opus2::{Application, Channels, Encoder};

	fn noise_frame(seed: &mut u64, amp: f32) -> Frame {
		std::array::from_fn(|_| {
			*seed ^= *seed >> 12;
			*seed ^= *seed << 25;
			*seed ^= *seed >> 27;
			let val = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
			let unit = ((val >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
			unit * amp
		})
	}

	fn rms_db(samples: &[f32]) -> f64 {
		let mean_sq = samples
			.iter()
			.map(|&s| f64::from(s) * f64::from(s))
			.sum::<f64>()
			/ (samples.len().max(1) as f64);
		10.0 * (mean_sq + 1e-12).log10()
	}

	fn speech_like_signal(seed_init: u64, total_samples: usize) -> Vec<f32> {
		let mut seed = seed_init;
		let mut next = move || {
			seed ^= seed >> 12;
			seed ^= seed << 25;
			seed ^= seed >> 27;
			let val = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
			((val >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
		};
		let mut gain = 0.0_f32;
		let mut out = Vec::with_capacity(total_samples);
		for sample in 0..total_samples {
			if sample % (120 * 48) == 0 {
				gain = if next() > -0.2 {
					0.12 + 0.25 * next().abs()
				} else {
					0.0
				};
			}
			out.push(next() * gain);
		}
		out
	}

	#[test]
	fn lazy_allocation_keeps_idle_users_at_zero_cost_and_releases_on_off_or_remove() {
		let mut dsp = IncomingDsp::default();
		let mut frame = [0.25_f32; 960];

		assert!(!dsp.process_user_frame(42, &mut frame, IncomingSuppression::Off, &[], &[]));
		assert_eq!(dsp.active_count(), 0);
		assert_eq!(frame, [0.25_f32; 960]);

		let overrides = [(
			42,
			UserAudioProcessing {
				suppression: Some(IncomingSuppression::DeepFilterNet),
				..Default::default()
			},
		)];
		assert!(dsp.process_user_frame(42, &mut frame, IncomingSuppression::Off, &overrides, &[]));
		assert_eq!(dsp.active_count(), 1);
		// Other users remain zero-allocation.
		let mut other = [0.1_f32; 960];
		assert!(!dsp.process_user_frame(99, &mut other, IncomingSuppression::Off, &overrides, &[]));
		assert_eq!(dsp.active_count(), 1);
		assert_eq!(other, [0.1_f32; 960]);

		// Stream echo enabled without an active stream must pass voice through with 0 ms delay.
		let stream_only = [(
			42,
			UserAudioProcessing {
				far_end_aec: true,
				..Default::default()
			},
		)];
		let mut voice = std::array::from_fn(|i| ((i as f32) / 960.0) - 0.5);
		let expected = voice;
		assert!(dsp.process_user_frame(
			42,
			&mut voice,
			IncomingSuppression::Off,
			&stream_only,
			&[]
		));
		assert_eq!(voice, expected);
		assert!(dsp.users[0].stream_echo.is_some());
		assert!(dsp.users[0].self_echo.is_none());

		// Turning back to Off immediately frees the DSP state.
		assert!(!dsp.process_user_frame(42, &mut frame, IncomingSuppression::Off, &[], &[]));
		assert_eq!(dsp.active_count(), 0);

		// Explicit remove frees state too.
		assert!(dsp.process_user_frame(
			42,
			&mut frame,
			IncomingSuppression::DeepFilterNet,
			&[],
			&[]
		));
		assert_eq!(dsp.active_count(), 1);
		dsp.remove(42);
		assert_eq!(dsp.active_count(), 0);
	}

	#[test]
	fn incoming_denoiser_attenuates_remote_voice_noise_while_leaving_watched_stream_bit_exact() {
		let mut modes = vec![IncomingSuppression::DeepFilterNet];
		if dpdfnet::find_model_path(DpdfModel::Hr48k).is_some() {
			modes.push(IncomingSuppression::DpdfNet48k);
		}

		for mode in modes {
			let mut mixer_off = Mixer::default();
			let mut mixer_on = Mixer::default();
			mixer_off.announce(7, 700).unwrap();
			mixer_on.announce(7, 700).unwrap();

			let mut encoder = Encoder::new(48_000, Channels::Mono, Application::Voip).unwrap();
			let mut seed = 0x1234_5678_9ABC_DEF0_u64;
			let mut raw_voice = Vec::new();
			let mut denoised_voice = Vec::new();

			// Synthetic music for watched Go Live stream (must bypass all voice denoisers).
			let stream_music: Frame = std::array::from_fn(|i| {
				let t = i as f32 / 48_000.0;
				(2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.3
			});

			let overrides = [(
				7,
				UserAudioProcessing {
					suppression: Some(mode),
					..Default::default()
				},
			)];

			for seq in 0..45u16 {
				let pcm = noise_frame(&mut seed, 0.15);
				let mut encoded = [0u8; 1275];
				let len = encoder.encode_float(&pcm, &mut encoded).unwrap();
				let pkt = encoded[..len].to_vec();
				mixer_off.push(700, seq, pkt.clone());
				mixer_on.push(700, seq, pkt);

				let (off_frame, _) =
					mixer_off.pop_with_processing(&[], IncomingSuppression::Off, &[], &[]);
				let (on_frame, _) =
					mixer_on.pop_with_processing(&[], IncomingSuppression::Off, &overrides, &[]);

				if let (Some(off), Some(on)) = (off_frame, on_frame) {
					if seq >= 20 {
						raw_voice.extend_from_slice(&off);
						denoised_voice.extend_from_slice(&on);
					}
					let stream_only_off =
						PlaybackFrame::mix(None, [PlaybackFrame::from(stream_music)]).unwrap();
					let stream_only_on =
						PlaybackFrame::mix(None, [PlaybackFrame::from(stream_music)]).unwrap();
					assert_eq!(stream_only_off.samples, stream_music);
					assert_eq!(stream_only_off.samples, stream_only_on.samples);

					let combined =
						PlaybackFrame::mix(Some(on), [PlaybackFrame::from(stream_music)]).unwrap();
					for i in 0..960 {
						let recovered = combined.samples[i] - on[i];
						assert!((recovered - stream_music[i]).abs() < 1e-6);
					}
				}
			}

			let attenuation_db = rms_db(&raw_voice) - rms_db(&denoised_voice);
			assert!(
				attenuation_db > 15.0,
				"{mode:?}: expected >15 dB incoming noise attenuation, got {attenuation_db:.2} dB"
			);
		}
	}

	#[test]
	fn stream_echo_auto_aligns_across_negative_zero_positive_delays_and_relocks_after_jump() {
		const FRAMES: usize = 350; // 7.0 seconds
		const TOTAL: usize = FRAMES * 960;
		let stream_signal = speech_like_signal(0xFEED_FACE_CAFE_BABE_u64, TOTAL);
		let rir = [0.40_f32, 0.16, -0.09, 0.05, -0.02];
		let mut echo_signal = vec![0.0_f32; TOTAL];
		for i in 0..TOTAL {
			let mut acc = 0.0_f32;
			for (tap, &h) in rir.iter().enumerate() {
				if i >= tap {
					acc += h * stream_signal[i - tap];
				}
			}
			echo_signal[i] = acc;
		}
		// Near-end speech during final second (frames 300..350) to verify double-talk survival.
		let mut speech = vec![0.0_f32; TOTAL];
		for (i, slot) in speech.iter_mut().enumerate().skip(300 * 960) {
			let t = i as f32 / 48_000.0;
			*slot = 0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
				+ 0.15 * (2.0 * std::f32::consts::PI * 660.0 * t).sin();
		}

		// Test non-causal (-60 ms), zero (0 ms), and causal (+60 ms, +200 ms) stream delays
		// with fully automatic alignment (no manual Align ms).
		for delay_ms in [-60_i32, 0, 60, 200] {
			let mut dsp = IncomingDsp::default();
			let overrides = [(
				77_u64,
				UserAudioProcessing {
					suppression: Some(IncomingSuppression::Off),
					far_end_aec: true,
					self_echo_aec: false,
				},
			)];
			let delay_samples = delay_ms * 48;

			let mut echo_in = Vec::new();
			let mut echo_out = Vec::new();
			let mut double_talk_out = Vec::new();
			let mut double_talk_speech = Vec::new();

			for f in 0..FRAMES {
				let start = f * 960;
				let mut ref_frame = [0.0_f32; 960];
				ref_frame.copy_from_slice(&stream_signal[start..start + 960]);

				let mut mic_frame = [0.0_f32; 960];
				for j in 0..960 {
					let idx = (start + j) as i32 - delay_samples;
					let bleed = if idx >= 0 && (idx as usize) < TOTAL {
						echo_signal[idx as usize]
					} else {
						0.0
					};
					mic_frame[j] = (speech[start + j] + bleed).clamp(-1.0, 1.0);
				}

				let raw_mic = mic_frame;
				assert!(dsp.process_user_frame(
					77,
					&mut mic_frame,
					IncomingSuppression::Off,
					&overrides,
					&[(77, ref_frame)],
				));

				if (220..295).contains(&f) {
					echo_in.extend_from_slice(&raw_mic);
					echo_out.extend_from_slice(&mic_frame);
				}
				if (315..345).contains(&f) {
					double_talk_out.extend_from_slice(&mic_frame);
					double_talk_speech.extend_from_slice(&speech[start..start + 960]);
				}
			}

			let voice_delay = dsp.users[0]
				.stream_echo
				.as_ref()
				.map_or(u16::MAX, |s| s.voice_delay.delay_ms());
			if delay_ms >= 0 {
				assert_eq!(
					voice_delay, 0,
					"delay={delay_ms}ms: causal stream must keep 0 ms added voice delay"
				);
			} else {
				assert!(
					(80..=140).contains(&voice_delay),
					"delay={delay_ms}ms: expected auto non-causal voice delay ~100 ms, got {voice_delay} ms"
				);
			}

			let erle_db = rms_db(&echo_in) - rms_db(&echo_out);
			assert!(
				erle_db >= 12.0,
				"delay={delay_ms}ms: expected ERLE >= 12 dB, got {erle_db:.2} dB"
			);

			let speech_in_db = rms_db(&double_talk_speech);
			let dt_out_db = rms_db(&double_talk_out);
			assert!(
				dt_out_db > speech_in_db - 10.0,
				"delay={delay_ms}ms: double-talk speech over-attenuated (in={speech_in_db:.2} dB, out={dt_out_db:.2} dB)"
			);
		}

		// Mid-stream lag spike jump: +40 ms -> -80 ms (simulating Go Live buffer lag spike).
		const JUMP_FRAMES: usize = 500;
		const JUMP_TOTAL: usize = JUMP_FRAMES * 960;
		let jump_stream = speech_like_signal(0xABCD_1234_5678_9EF0_u64, JUMP_TOTAL);
		let mut dsp = IncomingDsp::default();
		let overrides = [(
			77_u64,
			UserAudioProcessing {
				suppression: Some(IncomingSuppression::Off),
				far_end_aec: true,
				self_echo_aec: false,
			},
		)];
		let (mut after_in, mut after_out) = (Vec::new(), Vec::new());
		for f in 0..JUMP_FRAMES {
			let start = f * 960;
			let mut ref_frame = [0.0_f32; 960];
			ref_frame.copy_from_slice(&jump_stream[start..start + 960]);
			let delay_samples = if f < 200 { 40 * 48_i32 } else { -80 * 48_i32 };
			let mut mic_frame = [0.0_f32; 960];
			for j in 0..960 {
				let idx = (start + j) as i32 - delay_samples;
				mic_frame[j] = if idx >= 0 && (idx as usize) < JUMP_TOTAL {
					0.5 * jump_stream[idx as usize]
				} else {
					0.0
				};
			}
			let raw_mic = mic_frame;
			assert!(dsp.process_user_frame(
				77,
				&mut mic_frame,
				IncomingSuppression::Off,
				&overrides,
				&[(77, ref_frame)],
			));
			if f >= 400 {
				after_in.extend_from_slice(&raw_mic);
				after_out.extend_from_slice(&mic_frame);
			}
		}
		let relocked_voice_delay = dsp.users[0]
			.stream_echo
			.as_ref()
			.map_or(0, |s| s.voice_delay.delay_ms());
		assert!(
			(100..=150).contains(&relocked_voice_delay),
			"expected re-locked voice delay ~120 ms after lag jump, got {relocked_voice_delay} ms"
		);
		let relocked_erle = rms_db(&after_in) - rms_db(&after_out);
		assert!(
			relocked_erle >= 12.0,
			"expected ERLE >= 12 dB after lag jump, got {relocked_erle:.2} dB"
		);

		// Stopping the stream releases any added voice delay back to 0 ms.
		for _ in 0..NO_STREAM_RESET_TICKS {
			let mut idle = [0.1_f32; 960];
			assert!(dsp.process_user_frame(
				77,
				&mut idle,
				IncomingSuppression::Off,
				&overrides,
				&[],
			));
		}
		assert_eq!(
			dsp.users[0]
				.stream_echo
				.as_ref()
				.map_or(u16::MAX, |s| s.voice_delay.delay_ms()),
			0
		);
	}

	#[test]
	fn self_echo_stage_finds_round_trip_lag_relocks_after_jump_and_cancels_the_local_voice() {
		// The local user's gated noise "speech" returns 300 ms later at 60% level, then jumps
		// to 460 ms (simulating a network jitter spike) and must automatically re-lock.
		const TICKS: usize = 700;
		let local = speech_like_signal(0x1234_5678_9ABC_DEF1_u64, TICKS * 960);
		let overrides = [(
			77_u64,
			UserAudioProcessing {
				suppression: Some(IncomingSuppression::Off),
				far_end_aec: false,
				self_echo_aec: true,
			},
		)];
		let mut dsp = IncomingDsp::default();
		let (mut raw_initial, mut cleaned_initial) = (Vec::new(), Vec::new());
		let (mut raw_after, mut cleaned_after) = (Vec::new(), Vec::new());
		for tick in 0..TICKS {
			let start = tick * 960;
			let mut mic: Frame = [0.0; 960];
			mic.copy_from_slice(&local[start..start + 960]);
			dsp.push_local_reference(Some(&mic));
			let lag_samples = if tick < 350 { 300 * 48 } else { 460 * 48 };
			let mut remote: Frame = std::array::from_fn(|i| {
				let index = start + i;
				if index >= lag_samples {
					0.6 * local[index - lag_samples]
				} else {
					0.0
				}
			});
			let before = remote;
			assert!(dsp.process_user_frame(
				77,
				&mut remote,
				IncomingSuppression::Off,
				&overrides,
				&[]
			));
			if (250..340).contains(&tick) {
				raw_initial.extend_from_slice(&before);
				cleaned_initial.extend_from_slice(&remote);
			}
			if tick >= 580 {
				raw_after.extend_from_slice(&before);
				cleaned_after.extend_from_slice(&remote);
			}
		}
		assert!(dsp.users[0].stream_echo.is_none());
		let erle_initial = rms_db(&raw_initial) - rms_db(&cleaned_initial);
		assert!(
			erle_initial >= 10.0,
			"expected initial self-echo ERLE >= 10 dB, got {erle_initial:.2} dB"
		);
		let lag = dsp.users[0].self_echo.as_ref().and_then(|echo| echo.lag);
		assert!(
			lag.is_some_and(|hops| (45..=47).contains(&hops)),
			"estimated lag after jump {lag:?} hops, expected about 46"
		);
		let erle_after = rms_db(&raw_after) - rms_db(&cleaned_after);
		assert!(
			erle_after >= 10.0,
			"expected re-locked self-echo ERLE >= 10 dB, got {erle_after:.2} dB"
		);
	}
}
