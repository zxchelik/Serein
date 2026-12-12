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

/// Fixed compile-time alignment ring buffer capacity: 250 ms at 48 kHz = 12,000 f32 samples (48 KB).
const MAX_ALIGN_SAMPLES: usize = 250 * 48;

/// Bounded causal delay ring buffer for aligning a remote participant's voice track behind
/// their watched Go Live stream reference so Far-End AEC3 always sees a causal echo path.
struct DelayLine {
	buffer: Box<[f32; MAX_ALIGN_SAMPLES]>,
	write: usize,
	delay_samples: usize,
}

impl DelayLine {
	fn new(align_ms: u16) -> Self {
		let mut line = Self {
			buffer: Box::new([0.0; MAX_ALIGN_SAMPLES]),
			write: 0,
			delay_samples: 0,
		};
		line.set_delay_ms(align_ms);
		line
	}

	fn set_delay_ms(&mut self, align_ms: u16) {
		let clamped = usize::from(align_ms.min(UserAudioProcessing::MAX_ALIGN_MS)) * 48;
		if clamped != self.delay_samples {
			self.buffer.fill(0.0);
			self.write = 0;
			self.delay_samples = clamped;
		}
	}

	fn reset(&mut self) {
		self.buffer.fill(0.0);
		self.write = 0;
	}

	fn process_frame(&mut self, frame: &mut Frame) {
		let delay = self.delay_samples;
		if delay == 0 {
			return;
		}
		for sample in frame.iter_mut() {
			let input = *sample;
			let read = (self.write + MAX_ALIGN_SAMPLES - delay) % MAX_ALIGN_SAMPLES;
			*sample = self.buffer[read];
			self.buffer[self.write] = input;
			self.write = (self.write + 1) % MAX_ALIGN_SAMPLES;
		}
	}
}

/// Per-user Far-End AEC3 instance cancelling a remote participant's own watched stream audio
/// bleeding from their speakers back into their microphone.
struct FarEndAec {
	processor: AudioProcessing,
	delay: DelayLine,
	align_ms: u16,
}

impl FarEndAec {
	fn new(align_ms: u16) -> Self {
		let processor = AudioProcessing::builder()
			.config(Config {
				echo_canceller: Some(EchoCanceller::default()),
				..Default::default()
			})
			.capture_config(StreamConfig::new(48_000, 1))
			.render_config(StreamConfig::new(48_000, 1))
			.build();
		Self {
			processor,
			delay: DelayLine::new(align_ms),
			align_ms,
		}
	}

	fn configure(&mut self, align_ms: u16) {
		let align_ms = align_ms.min(UserAudioProcessing::MAX_ALIGN_MS);
		if self.align_ms != align_ms {
			self.align_ms = align_ms;
			self.delay.set_delay_ms(align_ms);
			self.reset_aec_only();
		}
	}

	fn reset_aec_only(&mut self) {
		let config = StreamConfig::new(48_000, 1);
		self.processor.initialize(config, config, config, config);
	}

	fn reset(&mut self) {
		self.delay.reset();
		self.reset_aec_only();
	}

	fn process_frame(&mut self, voice: &mut Frame, reference: &Frame) {
		// Delay the remote voice track so the digital stream reference reliably precedes
		// acoustic speaker-to-mic bleed even when Go Live audio lags voice packets.
		self.delay.process_frame(voice);
		let mut render_out = [0.0_f32; 480];
		let mut capture_out = [0.0_f32; 480];
		for (ref_hop, voice_hop) in reference
			.as_chunks::<480>()
			.0
			.iter()
			.zip(voice.as_chunks_mut::<480>().0.iter_mut())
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

// [serein-audio-fork] begin: self-echo cancellation (the user's own transmitted voice returning
// through a remote participant's speakers and microphone).
const HOP: usize = 480;
/// Envelope window used for lag estimation: 200 hops of 10 ms = 2 s.
const ENV_WINDOW: usize = 200;
const ENV_MIN_LAG: usize = 4;
/// Largest estimated round-trip lag: 120 hops = 1.2 s.
const ENV_MAX_LAG: usize = 120;
const ENV_LEN: usize = ENV_WINDOW + ENV_MAX_LAG + 1;
/// Local microphone history: 65,536 samples at 48 kHz (~1.36 s, 256 KB), allocated lazily.
const LOCAL_RING: usize = 65_536;
/// The reference leads the estimated echo by this many hops so AEC3 sees a short causal path.
const AEC_LEAD_HOPS: usize = 4;
const ESTIMATE_EVERY: u32 = 25;
const MIN_CORRELATION: f32 = 0.45;
/// Keep recording the local reference for 2 s after the last user that needed it.
const LOCAL_KEEPALIVE_TICKS: u16 = 100;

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

/// Recent audio the local user actually transmitted, shared by every user's self-echo stage.
struct LocalRef {
	pcm: Box<[f32]>,
	write: usize,
	env: EnvRing,
	tick: u64,
}

impl LocalRef {
	fn new() -> Self {
		Self {
			pcm: vec![0.0; LOCAL_RING].into_boxed_slice(),
			write: 0,
			env: EnvRing::new(),
			tick: 0,
		}
	}

	fn push(&mut self, frame: Option<&Frame>) {
		let silence = [0.0_f32; 960];
		let frame = frame.unwrap_or(&silence);
		for &sample in frame {
			self.pcm[self.write] = if sample.is_finite() {
				sample.clamp(-1.0, 1.0)
			} else {
				0.0
			};
			self.write = (self.write + 1) % LOCAL_RING;
		}
		self.env.push_frame(frame);
		self.tick += 1;
	}

	/// One frame ending `delay` samples before now.
	fn read_delayed(&self, dst: &mut Frame, delay: usize) -> bool {
		if delay + dst.len() > LOCAL_RING {
			return false;
		}
		let start = (self.write + LOCAL_RING - delay - dst.len()) % LOCAL_RING;
		for (index, slot) in dst.iter_mut().enumerate() {
			*slot = self.pcm[(start + index) % LOCAL_RING];
		}
		true
	}
}

/// Per-user stage: estimates the round-trip echo lag of the local voice inside this participant's
/// audio, then runs AEC3 against the local transmitted voice delayed to that lag.
struct SelfEcho {
	aec: FarEndAec,
	env: Box<EnvRing>,
	last_tick: u64,
	seen: bool,
	lag: Option<usize>,
	candidate: Option<usize>,
	calls: u32,
}

impl SelfEcho {
	fn new() -> Self {
		Self {
			aec: FarEndAec::new(0),
			env: Box::new(EnvRing::new()),
			last_tick: 0,
			seen: false,
			lag: None,
			candidate: None,
			calls: 0,
		}
	}

	fn reset(&mut self) {
		self.aec.reset();
		*self.env = EnvRing::new();
		self.last_tick = 0;
		self.seen = false;
		self.lag = None;
		self.candidate = None;
		self.calls = 0;
	}

	fn process(&mut self, voice: &mut Frame, local: &LocalRef) {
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

	/// Normalised envelope cross-correlation; a lag is adopted only after two agreeing estimates.
	fn update_lag(&mut self, mic: &EnvRing) {
		if self.env.filled < ENV_WINDOW || mic.filled < ENV_WINDOW + ENV_MIN_LAG {
			return;
		}
		let max_lag = (mic.filled - ENV_WINDOW).min(ENV_MAX_LAG);
		let n = ENV_WINDOW as f32;
		let (mut sum_u, mut sum_u2) = (0.0_f32, 0.0_f32);
		for age in 0..ENV_WINDOW {
			let value = self.env.age(age);
			sum_u += value;
			sum_u2 += value * value;
		}
		let mean_u = sum_u / n;
		let var_u = sum_u2 / n - mean_u * mean_u;
		if mean_u < 3e-4 || var_u < 1e-9 {
			return;
		}
		let mut best = (0_usize, 0.0_f32);
		for lag in ENV_MIN_LAG..=max_lag {
			let (mut sum_m, mut sum_m2, mut sum_um) = (0.0_f32, 0.0_f32, 0.0_f32);
			for age in 0..ENV_WINDOW {
				let m = mic.age(age + lag);
				sum_m += m;
				sum_m2 += m * m;
				sum_um += self.env.age(age) * m;
			}
			let mean_m = sum_m / n;
			let var_m = sum_m2 / n - mean_m * mean_m;
			if var_m < 1e-9 {
				continue;
			}
			let corr = (sum_um / n - mean_u * mean_m) / (var_u * var_m).sqrt();
			if corr > best.1 {
				best = (lag, corr);
			}
		}
		if best.1 < MIN_CORRELATION {
			self.candidate = None;
			return;
		}
		if self.candidate.is_some_and(|c| c.abs_diff(best.0) <= 2) {
			if self.lag.is_none_or(|lag| lag.abs_diff(best.0) > 1) {
				self.lag = Some(best.0);
				self.aec.reset_aec_only();
			}
			self.candidate = None;
		} else {
			self.candidate = Some(best.0);
		}
	}
}
// [serein-audio-fork] end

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

	fn process_hop(&mut self, hop: &mut [f32; 480]) {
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
	aec: Option<FarEndAec>,
	self_echo: Option<SelfEcho>, // [serein-audio-fork]
}

/// Manages lazy, bounded per-user incoming DSP instances (Far-End AEC3 + speech denoiser).
///
/// Untouched users (`Off` and `far_end_aec = false`) allocate zero DSP state and incur zero CPU.
#[derive(Default)]
pub(crate) struct IncomingDsp {
	users: Vec<UserDsp>,
	local: Option<Box<LocalRef>>,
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
			if let Some(aec) = &mut entry.aec {
				aec.reset();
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

	/// Build the mono render reference frame for `user` from active watched streams.
	fn collect_reference(user: u64, stream_refs: &[(u64, Frame)]) -> Frame {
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
		if matched {
			for sample in &mut reference {
				*sample = sample.clamp(-1.0, 1.0);
			}
		}
		reference
	}

	/// Process one 20 ms 48 kHz mono remote voice frame in place.
	///
	/// Order: causal delay + Far-End AEC3 (if enabled) → optional post-AEC speech denoiser.
	/// Returns `true` if any DSP modified the frame, or `false` if bypassed.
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
		if mode == IncomingSuppression::Off && !cfg.far_end_aec {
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
				match &mut entry.aec {
					Some(aec) => aec.configure(cfg.aec_align_ms),
					None => entry.aec = Some(FarEndAec::new(cfg.aec_align_ms)),
				}
				if entry.self_echo.is_none() {
					entry.self_echo = Some(SelfEcho::new());
				}
			} else {
				entry.aec = None;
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
				aec: cfg.far_end_aec.then(|| FarEndAec::new(cfg.aec_align_ms)),
				self_echo: cfg.far_end_aec.then(SelfEcho::new),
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
		if let Some(aec) = &mut entry.aec {
			let reference = Self::collect_reference(user, stream_refs);
			aec.process_frame(frame, &reference);
		}
		if let Some(echo) = &mut entry.self_echo {
			self.local_ttl = LOCAL_KEEPALIVE_TICKS;
			let local = self.local.get_or_insert_with(|| Box::new(LocalRef::new()));
			echo.process(frame, local);
		}

		if let Some(denoiser) = &mut entry.denoiser {
			for hop in frame.as_chunks_mut::<480>().0 {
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

		// Turning back to Off immediately frees the denoiser state.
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
	fn far_end_aec3_cancels_stream_bleed_across_negative_zero_and_positive_delays() {
		// Synthesize 4.0 seconds (200 frames of 20 ms) of wideband stream audio M(t) +
		// synthetic speech burst S(t) during the final second (double-talk check).
		const FRAMES: usize = 200;
		const TOTAL: usize = FRAMES * 960;
		let mut seed = 0xFEED_FACE_CAFE_BABE_u64;
		let mut stream_signal = Vec::with_capacity(TOTAL);
		for i in 0..TOTAL {
			seed ^= seed >> 12;
			seed ^= seed << 25;
			seed ^= seed >> 27;
			let val = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
			let white = ((val >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
			// Modulate wideband noise with speech/music-like envelope so AEC3 converges briskly.
			let t = i as f32 / 48_000.0;
			let env = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 2.3 * t).sin();
			stream_signal.push(white * 0.35 * env);
		}
		// Short acoustic room impulse response h (multi-tap speaker-to-mic path).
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
		// Near-end (remote participant) speech during frames 160..200 (distinct harmonic voice).
		let mut speech = vec![0.0_f32; TOTAL];
		for (i, slot) in speech.iter_mut().enumerate().skip(160 * 960) {
			let t = i as f32 / 48_000.0;
			*slot = 0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
				+ 0.15 * (2.0 * std::f32::consts::PI * 660.0 * t).sin();
		}

		// Test negative (-40 ms), zero (0 ms), and positive (+40 ms, +100 ms) relative delays
		// with causal alignment set to 80 ms (effective echo lags: 40, 80, 120, 180 ms).
		for delay_ms in [-40_i32, 0, 40, 100] {
			let mut dsp = IncomingDsp::default();
			let overrides = [(
				77_u64,
				UserAudioProcessing {
					suppression: Some(IncomingSuppression::Off),
					far_end_aec: true,
					aec_align_ms: 80,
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
				let processed = dsp.process_user_frame(
					77,
					&mut mic_frame,
					IncomingSuppression::Off,
					&overrides,
					&[(77, ref_frame)],
				);
				assert!(processed);

				// Measure ERLE on converged echo-only window (frames 100..155).
				if (100..155).contains(&f) {
					echo_in.extend_from_slice(&raw_mic);
					echo_out.extend_from_slice(&mic_frame);
				}
				// Measure double-talk window (frames 170..195, after 80 ms alignment shift).
				if (170..195).contains(&f) {
					double_talk_out.extend_from_slice(&mic_frame);
					double_talk_speech
						.extend_from_slice(&speech[start - 80 * 48..start - 80 * 48 + 960]);
				}
			}

			let erle_db = rms_db(&echo_in) - rms_db(&echo_out);
			assert!(
				erle_db >= 12.0,
				"delay={delay_ms}ms: expected ERLE >= 12 dB, got {erle_db:.2} dB"
			);

			// Verify speech survives double-talk (not collapsed to silence).
			let speech_in_db = rms_db(&double_talk_speech);
			let dt_out_db = rms_db(&double_talk_out);
			assert!(
				dt_out_db > speech_in_db - 10.0,
				"delay={delay_ms}ms: double-talk speech over-attenuated (in={speech_in_db:.2} dB, out={dt_out_db:.2} dB)"
			);
		}
	}

	#[test]
	fn self_echo_stage_finds_round_trip_lag_and_cancels_the_local_voice() {
		// The local user's gated noise "speech" returns 300 ms later at 60% level through a
		// remote participant's speakers and microphone.
		const TICKS: usize = 600;
		const LAG_SAMPLES: usize = 300 * 48;
		let mut seed = 0x1234_5678_9ABC_DEF1_u64;
		let mut next = move || {
			seed ^= seed >> 12;
			seed ^= seed << 25;
			seed ^= seed >> 27;
			let val = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
			((val >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
		};
		let mut gain = 0.0_f32;
		let mut local = Vec::with_capacity(TICKS * 960);
		for sample in 0..TICKS * 960 {
			if sample % (150 * 48) == 0 {
				gain = if next() > -0.2 {
					0.1 + 0.25 * next().abs()
				} else {
					0.0
				};
			}
			local.push(next() * gain);
		}
		let overrides = [(
			77_u64,
			UserAudioProcessing {
				suppression: Some(IncomingSuppression::Off),
				far_end_aec: true,
				aec_align_ms: 0,
			},
		)];
		let mut dsp = IncomingDsp::default();
		let (mut raw, mut cleaned) = (Vec::new(), Vec::new());
		for tick in 0..TICKS {
			let start = tick * 960;
			let mut mic: Frame = [0.0; 960];
			mic.copy_from_slice(&local[start..start + 960]);
			dsp.push_local_reference(Some(&mic));
			let mut remote: Frame = std::array::from_fn(|i| {
				let index = start + i;
				if index >= LAG_SAMPLES {
					0.6 * local[index - LAG_SAMPLES]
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
			if tick >= 450 {
				raw.extend_from_slice(&before);
				cleaned.extend_from_slice(&remote);
			}
		}
		let lag = dsp.users[0].self_echo.as_ref().and_then(|echo| echo.lag);
		assert!(
			lag.is_some_and(|hops| (29..=31).contains(&hops)),
			"estimated lag {lag:?} hops, expected about 30"
		);
		let erle_db = rms_db(&raw) - rms_db(&cleaned);
		assert!(
			erle_db >= 10.0,
			"expected self-echo ERLE >= 10 dB, got {erle_db:.2} dB"
		);
	}
}
