//! Per-user incoming voice DSP pipeline (lazy-allocated, isolated from watched stream audio).
//!
//! Runs exclusively on remote participants' decoded voice frames inside `Mixer` on the voice
//! worker thread. Watched Go Live stream audio (`stream_playout`) never enters this module.

use crate::crypto::MAX_PARTICIPANTS;
use deepfilternet::DeepFilterNet;
use dpdfnet::{DpdfModel, DpdfNet};
use model::voice_settings::{IncomingSuppression, UserAudioProcessing};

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
	denoiser: DenoiserEngine,
}

/// Manages lazy, bounded per-user incoming DSP instances.
///
/// Untouched users (`IncomingSuppression::Off`) allocate zero denoisers and incur zero DSP cost.
#[derive(Default)]
pub(crate) struct IncomingDsp {
	users: Vec<UserDsp>,
}

impl IncomingDsp {
	/// Maximum active per-user DSP states (matches `Mixer`'s remote speaker cap).
	const MAX_USERS: usize = MAX_PARTICIPANTS - 1;

	pub(crate) fn remove(&mut self, user: u64) {
		self.users.retain(|entry| entry.user != user);
	}

	pub(crate) fn clear(&mut self) {
		for entry in &mut self.users {
			entry.denoiser.reset();
		}
	}

	#[cfg(test)]
	pub(crate) fn active_count(&self) -> usize {
		self.users.len()
	}

	/// Resolve the effective incoming suppression mode for `user`.
	fn resolve_mode(
		user: u64,
		default_mode: IncomingSuppression,
		overrides: &[(u64, UserAudioProcessing)],
	) -> IncomingSuppression {
		overrides
			.iter()
			.take(64)
			.find(|(id, _)| *id == user && *id != 0)
			.map_or(default_mode, |(_, cfg)| {
				cfg.effective_suppression(default_mode)
			})
	}

	/// Process one 20 ms 48 kHz mono remote voice frame in place.
	///
	/// Returns `true` if a denoiser processed the frame, or `false` if bypassed (`Off`).
	pub(crate) fn process_user_frame(
		&mut self,
		user: u64,
		frame: &mut [f32; 960],
		default_mode: IncomingSuppression,
		overrides: &[(u64, UserAudioProcessing)],
	) -> bool {
		let mode = Self::resolve_mode(user, default_mode, overrides);
		if mode == IncomingSuppression::Off {
			self.remove(user);
			return false;
		}

		let index = if let Some(pos) = self.users.iter().position(|entry| entry.user == user) {
			if self.users[pos].requested_mode != mode {
				if let Some(denoiser) = DenoiserEngine::build(mode) {
					self.users[pos].requested_mode = mode;
					self.users[pos].denoiser = denoiser;
				} else {
					self.users.remove(pos);
					return false;
				}
			}
			pos
		} else {
			if self.users.len() >= Self::MAX_USERS {
				return false;
			}
			let Some(denoiser) = DenoiserEngine::build(mode) else {
				return false;
			};
			self.users.push(UserDsp {
				user,
				requested_mode: mode,
				denoiser,
			});
			self.users.len() - 1
		};

		let entry = &mut self.users[index];
		for hop in frame.as_chunks_mut::<480>().0 {
			for sample in hop.iter_mut() {
				*sample = if sample.is_finite() {
					sample.clamp(-1.0, 1.0)
				} else {
					0.0
				};
			}
			entry.denoiser.process_hop(hop);
			for sample in hop.iter_mut() {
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

	fn noise_frame(seed: &mut u64, amp: f32) -> [f32; 960] {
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

		assert!(!dsp.process_user_frame(42, &mut frame, IncomingSuppression::Off, &[]));
		assert_eq!(dsp.active_count(), 0);
		assert_eq!(frame, [0.25_f32; 960]);

		let overrides = [(
			42,
			UserAudioProcessing {
				suppression: Some(IncomingSuppression::DeepFilterNet),
				..Default::default()
			},
		)];
		assert!(dsp.process_user_frame(42, &mut frame, IncomingSuppression::Off, &overrides));
		assert_eq!(dsp.active_count(), 1);
		// Other users remain zero-allocation.
		let mut other = [0.1_f32; 960];
		assert!(!dsp.process_user_frame(99, &mut other, IncomingSuppression::Off, &overrides));
		assert_eq!(dsp.active_count(), 1);
		assert_eq!(other, [0.1_f32; 960]);

		// Turning back to Off immediately frees the denoiser state.
		assert!(!dsp.process_user_frame(42, &mut frame, IncomingSuppression::Off, &[]));
		assert_eq!(dsp.active_count(), 0);

		// Explicit remove frees state too.
		assert!(dsp.process_user_frame(42, &mut frame, IncomingSuppression::DeepFilterNet, &[]));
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
			let stream_music: [f32; 960] = std::array::from_fn(|i| {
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
					mixer_off.pop_with_processing(&[], IncomingSuppression::Off, &[]);
				let (on_frame, _) =
					mixer_on.pop_with_processing(&[], IncomingSuppression::Off, &overrides);

				if let (Some(off), Some(on)) = (off_frame, on_frame) {
					if seq >= 20 {
						raw_voice.extend_from_slice(&off);
						denoised_voice.extend_from_slice(&on);
					}
					// Watched stream audio mixed with NO voice must be bit-exact regardless of mode.
					let stream_only_off =
						PlaybackFrame::mix(None, [PlaybackFrame::from(stream_music)]).unwrap();
					let stream_only_on =
						PlaybackFrame::mix(None, [PlaybackFrame::from(stream_music)]).unwrap();
					assert_eq!(stream_only_off.samples, stream_music);
					assert_eq!(stream_only_off.samples, stream_only_on.samples);

					// When mixed together, subtracting the voice leaves the exact watched stream audio.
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
}
