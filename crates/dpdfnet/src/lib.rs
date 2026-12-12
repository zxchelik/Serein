//! Streaming T=1 ONNX DPDFNet speech denoiser (48 kHz HR & 16 kHz Baseline).
//!
//! Runs strictly on the audio worker thread (never in CPAL callbacks or UI frames),
//! uses pre-allocated per-instance scratch buffers, and gracefully reports missing or
//! corrupt `.onnx` files without panicking.

use ort::{
	environment::Environment,
	ep::CPU,
	session::{
		Session,
		builder::{AutoDevicePolicy, GraphOptimizationLevel},
	},
	value::TensorRef,
};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::f64::consts::PI;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Supported DPDFNet T=1 ONNX model profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DpdfModel {
	/// 48 kHz high-resolution model (`dpdfnet2_48khz_hr_t1_fp32.onnx`, 10 ms hop = 480 samples).
	Hr48k,
	/// 16 kHz baseline model (`dpdfnet_baseline_t1_fp32.onnx`, 10 ms hop = 160 samples, resampled 48↔16 kHz).
	Baseline16k,
}

impl DpdfModel {
	/// Canonical filename searched inside model directories.
	pub const fn file_name(self) -> &'static str {
		match self {
			Self::Hr48k => "dpdfnet2_48khz_hr_t1_fp32.onnx",
			Self::Baseline16k => "dpdfnet_baseline_t1_fp32.onnx",
		}
	}
}

/// Non-fatal error returned when a DPDFNet model cannot be located, loaded, or validated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpdfError(String);

impl DpdfError {
	fn new(message: impl Into<String>) -> Self {
		Self(message.into())
	}
}

impl fmt::Display for DpdfError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(&self.0)
	}
}

impl std::error::Error for DpdfError {}

/// Maximum supported FFT size / state size to keep allocations bounded on untrusted metadata.
const MAX_N_FFT: usize = 2048;
const MAX_STATE_SIZE: usize = 512 * 1024;
/// Serein's audio worker always runs at 48 kHz with 10 ms hops (480 samples).
pub const STREAM_SAMPLE_RATE: u32 = 48_000;
pub const STREAM_HOP_SAMPLES: usize = 480;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

fn ort_environment() -> Result<&'static Environment, DpdfError> {
	ORT_ENV
		.get_or_init(|| {
			ort::init()
				.with_name("serein-dpdfnet")
				.with_telemetry(false)
				.with_execution_providers([CPU::default().build()])
				.build()
				.map_err(|err| format!("ONNX Runtime environment initialization failed: {err}"))
		})
		.as_ref()
		.map_err(|err| DpdfError::new(err.clone()))
}

/// Search candidate directories for the requested DPDFNet `.onnx` file.
///
/// Order:
/// 1. `SEREIN_DPDFNET_MODELS_DIR` environment variable
/// 2. App bundle resources (`<exe_dir>/../Resources/models/` and `<exe_dir>/models/`)
/// 3. User data directories (`~/.local/share/serein/models/` and platform data dir `serein/models/`)
pub fn find_model_path(model: DpdfModel) -> Option<PathBuf> {
	let filename = model.file_name();
	if let Some(dir) = std::env::var_os("SEREIN_DPDFNET_MODELS_DIR") {
		let candidate = PathBuf::from(dir).join(filename);
		if candidate.is_file() {
			return Some(candidate);
		}
	}
	if let Ok(exe) = std::env::current_exe()
		&& let Some(dir) = exe.parent()
	{
		for rel in ["../Resources/models", "models"] {
			let candidate = dir.join(rel).join(filename);
			if candidate.is_file() {
				return Some(candidate);
			}
		}
	}
	if let Some(home) = dirs::home_dir() {
		let candidate = home
			.join(".local")
			.join("share")
			.join("serein")
			.join("models")
			.join(filename);
		if candidate.is_file() {
			return Some(candidate);
		}
	}
	if let Some(data) = dirs::data_local_dir() {
		let candidate = data.join("serein").join("models").join(filename);
		if candidate.is_file() {
			return Some(candidate);
		}
	}
	None
}

/// Construct the exact Vorbis analysis/synthesis window used by DPDFNet.
/// Satisfies perfect 50%-overlap COLA: `w[i]^2 + w[i + n_fft/2]^2 == 1.0`.
pub fn make_vorbis_window(n_fft: usize) -> Vec<f32> {
	let n = n_fft as f64;
	(0..n_fft)
		.map(|i| {
			let inner = (PI * (i as f64 + 0.5) / n).sin();
			(0.5 * PI * inner * inner).sin() as f32
		})
		.collect()
}

/// Streaming 50%-overlap Vorbis STFT / ISTFT engine with pre-allocated scratch buffers.
pub struct VorbisStft {
	n_fft: usize,
	hop_length: usize,
	freq_bins: usize,
	win: Vec<f32>,
	stft_tail: Vec<f32>,
	ola_tail: Vec<f32>,
	r2c: Arc<dyn RealToComplex<f32>>,
	c2r: Arc<dyn ComplexToReal<f32>>,
	time_buf: Vec<f32>,
	freq_buf: Vec<Complex32>,
	r2c_scratch: Vec<Complex32>,
	c2r_scratch: Vec<Complex32>,
}

impl VorbisStft {
	pub fn new(n_fft: usize) -> Result<Self, DpdfError> {
		if n_fft == 0 || !n_fft.is_multiple_of(2) || n_fft > MAX_N_FFT {
			return Err(DpdfError::new(format!("Unsupported n_fft: {n_fft}")));
		}
		let hop_length = n_fft / 2;
		let freq_bins = hop_length + 1;
		let mut planner = RealFftPlanner::<f32>::new();
		let r2c = planner.plan_fft_forward(n_fft);
		let c2r = planner.plan_fft_inverse(n_fft);
		let r2c_scratch = r2c.make_scratch_vec();
		let c2r_scratch = c2r.make_scratch_vec();
		Ok(Self {
			n_fft,
			hop_length,
			freq_bins,
			win: make_vorbis_window(n_fft),
			stft_tail: vec![0.0; hop_length],
			ola_tail: vec![0.0; hop_length],
			r2c,
			c2r,
			time_buf: vec![0.0; n_fft],
			freq_buf: vec![Complex32::new(0.0, 0.0); freq_bins],
			r2c_scratch,
			c2r_scratch,
		})
	}

	pub fn reset(&mut self) {
		self.stft_tail.fill(0.0);
		self.ola_tail.fill(0.0);
	}

	/// Analyze one `hop_length` frame into interleaved `[re0, im0, re1, im1, ...]` (`freq_bins * 2`).
	pub fn analyze(&mut self, hop: &[f32], out_spec: &mut [f32]) {
		debug_assert_eq!(hop.len(), self.hop_length);
		debug_assert_eq!(out_spec.len(), self.freq_bins * 2);
		for i in 0..self.hop_length {
			self.time_buf[i] = self.stft_tail[i] * self.win[i];
			self.time_buf[self.hop_length + i] = hop[i] * self.win[self.hop_length + i];
		}
		self.stft_tail.copy_from_slice(hop);

		let _ = self.r2c.process_with_scratch(
			&mut self.time_buf,
			&mut self.freq_buf,
			&mut self.r2c_scratch,
		);
		for (i, c) in self.freq_buf.iter().enumerate() {
			out_spec[2 * i] = c.re;
			out_spec[2 * i + 1] = c.im;
		}
	}

	/// Synthesize one `hop_length` frame from interleaved `[re0, im0, ...]` (`freq_bins * 2`).
	pub fn synthesize(&mut self, in_spec: &[f32], out_hop: &mut [f32]) {
		debug_assert_eq!(in_spec.len(), self.freq_bins * 2);
		debug_assert_eq!(out_hop.len(), self.hop_length);
		for (i, c) in self.freq_buf.iter_mut().enumerate() {
			let re = in_spec[2 * i];
			let im = in_spec[2 * i + 1];
			*c = Complex32::new(
				if re.is_finite() { re } else { 0.0 },
				if im.is_finite() { im } else { 0.0 },
			);
		}
		// realfft requires DC and Nyquist imaginary parts to be zero.
		self.freq_buf[0].im = 0.0;
		self.freq_buf[self.freq_bins - 1].im = 0.0;

		let _ = self.c2r.process_with_scratch(
			&mut self.freq_buf,
			&mut self.time_buf,
			&mut self.c2r_scratch,
		);
		let inv_n = 1.0 / (self.n_fft as f32);
		for i in 0..self.hop_length {
			let first = self.time_buf[i] * inv_n * self.win[i];
			let second = self.time_buf[self.hop_length + i] * inv_n * self.win[self.hop_length + i];
			out_hop[i] = self.ola_tail[i] + first;
			self.ola_tail[i] = second;
		}
	}
}

/// Zeroth-order modified Bessel function of the first kind `I0(x)` for Kaiser window design.
fn bessel_i0(x: f64) -> f64 {
	let mut sum = 1.0_f64;
	let mut term = 1.0_f64;
	let half_x_sq = 0.25 * x * x;
	for k in 1..=30 {
		let kf = k as f64;
		term *= half_x_sq / (kf * kf);
		sum += term;
		if term < 1e-16 * sum {
			break;
		}
	}
	sum
}

/// Design a causal Kaiser-windowed low-pass FIR filter matching `scipy.signal.firwin`.
fn design_kaiser_fir(num_taps: usize, cutoff_nyquist: f64, beta: f64, gain: f64) -> Vec<f32> {
	let alpha = 0.5 * (num_taps - 1) as f64;
	let i0_beta = bessel_i0(beta);
	let mut taps = Vec::with_capacity(num_taps);
	let mut sum = 0.0_f64;
	for n in 0..num_taps {
		let m = n as f64 - alpha;
		let sinc = if m.abs() < 1e-12 {
			cutoff_nyquist
		} else {
			(PI * cutoff_nyquist * m).sin() / (PI * m)
		};
		let ratio = if alpha > 0.0 {
			((n as f64 - alpha) / alpha).clamp(-1.0, 1.0)
		} else {
			0.0
		};
		let win = bessel_i0(beta * (1.0 - ratio * ratio).max(0.0).sqrt()) / i0_beta;
		let h = sinc * win;
		taps.push(h);
		sum += h;
	}
	let scale = if sum.abs() > 1e-12 { gain / sum } else { 1.0 };
	taps.into_iter().map(|h| (h * scale) as f32).collect()
}

/// Causal click-free stateful 3:1 FIR resampler for 48 kHz ↔ 16 kHz (480 ↔ 160 samples per 10 ms hop).
pub struct Resampler3x {
	dec_b: Vec<f32>,
	dec_hist: Vec<f32>,
	int_b: Vec<f32>,
	int_hist: Vec<f32>,
}

impl Resampler3x {
	const FACTOR: usize = 3;
	const NUM_TAPS: usize = 16 * Self::FACTOR + 1; // 49 taps

	pub fn new() -> Self {
		let cutoff = 0.9 / (Self::FACTOR as f64);
		let beta = 7.85;
		let dec_b = design_kaiser_fir(Self::NUM_TAPS, cutoff, beta, 1.0);
		let int_b = design_kaiser_fir(Self::NUM_TAPS, cutoff, beta, Self::FACTOR as f64);
		Self {
			dec_b,
			dec_hist: vec![0.0; Self::NUM_TAPS - 1],
			int_b,
			int_hist: vec![0.0; Self::NUM_TAPS - 1],
		}
	}

	pub fn reset(&mut self) {
		self.dec_hist.fill(0.0);
		self.int_hist.fill(0.0);
	}

	/// Decimate 480 samples at 48 kHz into 160 samples at 16 kHz.
	pub fn decimate_480_to_160(&mut self, input: &[f32; 480], output: &mut [f32; 160]) {
		let hist_len = self.dec_hist.len();
		for (out_idx, out_slot) in output.iter_mut().enumerate() {
			let n = out_idx * Self::FACTOR;
			let mut acc = 0.0_f32;
			for (k, &b) in self.dec_b.iter().enumerate() {
				let sample = if n >= k {
					input[n - k]
				} else {
					self.dec_hist[hist_len + n - k]
				};
				acc += b * sample;
			}
			*out_slot = acc;
		}
		self.dec_hist.copy_from_slice(&input[480 - hist_len..480]);
	}

	/// Interpolate 160 samples at 16 kHz into 480 samples at 48 kHz (zero-stuffed FIR).
	pub fn interpolate_160_to_480(&mut self, input: &[f32; 160], output: &mut [f32; 480]) {
		let hist_len = self.int_hist.len();
		// Zero-stuffed stream has non-zero samples only at indices divisible by 3.
		for (n, out_slot) in output.iter_mut().enumerate() {
			let mut acc = 0.0_f32;
			let phase = n % Self::FACTOR;
			let mut k = phase;
			while k < Self::NUM_TAPS {
				let sample = if n >= k {
					input[(n - k) / Self::FACTOR]
				} else {
					self.int_hist[hist_len + n - k]
				};
				acc += self.int_b[k] * sample;
				k += Self::FACTOR;
			}
			*out_slot = acc;
		}
		// Store last `hist_len` zero-stuffed samples for causal continuity across hops.
		for (i, slot) in self.int_hist.iter_mut().enumerate() {
			let idx = 480 - hist_len + i;
			*slot = if idx.is_multiple_of(Self::FACTOR) {
				input[idx / Self::FACTOR]
			} else {
				0.0
			};
		}
	}
}

impl Default for Resampler3x {
	fn default() -> Self {
		Self::new()
	}
}

fn parse_meta_usize(meta: &ort::session::ModelMetadata<'_>, key: &str) -> Result<usize, DpdfError> {
	let raw = meta
		.custom(key)
		.ok_or_else(|| DpdfError::new(format!("Missing ONNX metadata key '{key}'")))?;
	raw.trim()
		.parse::<usize>()
		.map_err(|_| DpdfError::new(format!("Invalid ONNX metadata integer for '{key}': {raw}")))
}

fn parse_meta_f32_list(
	meta: &ort::session::ModelMetadata<'_>,
	key: &str,
) -> Result<Vec<f32>, DpdfError> {
	let raw = meta
		.custom(key)
		.ok_or_else(|| DpdfError::new(format!("Missing ONNX metadata key '{key}'")))?;
	raw.split(',')
		.map(str::trim)
		.filter(|s| !s.is_empty())
		.map(|s| {
			s.parse::<f32>()
				.map_err(|_| DpdfError::new(format!("Invalid float in ONNX metadata '{key}': {s}")))
		})
		.collect()
}

/// Real-time streaming DPDFNet denoiser processing 10 ms 48 kHz mono hops (`[f32; 480]`).
pub struct DpdfNet {
	session: Session,
	model_sr: u32,
	hop_length: usize,
	freq_bins: usize,
	state_size: usize,
	erb_init: Vec<f32>,
	spec_init: Vec<f32>,
	state: Vec<f32>,
	spec_in: Vec<f32>,
	stft: VorbisStft,
	resampler: Option<Resampler3x>,
	hop_16k_in: [f32; 160],
	hop_16k_out: [f32; 160],
}

impl DpdfNet {
	/// Locate and load a DPDFNet model from standard search paths.
	pub fn load_default(model: DpdfModel) -> Result<Self, DpdfError> {
		let path = find_model_path(model).ok_or_else(|| {
			DpdfError::new(format!(
				"DPDFNet model '{}' not found (set SEREIN_DPDFNET_MODELS_DIR or place it in ~/.local/share/serein/models/)",
				model.file_name()
			))
		})?;
		Self::load_from_path(&path)
	}

	/// Load a DPDFNet T=1 ONNX model from an explicit filesystem path.
	pub fn load_from_path(path: &Path) -> Result<Self, DpdfError> {
		if !path.is_file() {
			return Err(DpdfError::new(format!(
				"DPDFNet model file does not exist: {}",
				path.display()
			)));
		}
		let env = ort_environment()?;
		let session = Session::builder(env)
			.map_err(|err| DpdfError::new(format!("ONNX session builder failed: {err}")))?
			.with_auto_device(AutoDevicePolicy::PreferCPU)
			.map_err(|err| DpdfError::new(format!("ONNX device policy config failed: {err}")))?
			.with_execution_providers([CPU::default().build()])
			.map_err(|err| DpdfError::new(format!("ONNX CPU provider config failed: {err}")))?
			.with_intra_threads(1)
			.map_err(|err| DpdfError::new(format!("ONNX intra-op thread config failed: {err}")))?
			.with_inter_threads(1)
			.map_err(|err| DpdfError::new(format!("ONNX inter-op thread config failed: {err}")))?
			.with_optimization_level(GraphOptimizationLevel::Level3)
			.map_err(|err| DpdfError::new(format!("ONNX graph optimization config failed: {err}")))?
			.commit_from_file(path)
			.map_err(|err| {
				DpdfError::new(format!(
					"Failed to load DPDFNet ONNX model '{}': {err}",
					path.display()
				))
			})?;

		let meta = session
			.metadata()
			.map_err(|err| DpdfError::new(format!("Failed to read ONNX metadata: {err}")))?;
		let model_sr = parse_meta_usize(&meta, "sample_rate")? as u32;
		let n_fft = parse_meta_usize(&meta, "n_fft")?;
		let hop_length = parse_meta_usize(&meta, "hop_length")?;
		let state_size = parse_meta_usize(&meta, "state_size")?;
		if n_fft == 0 || n_fft > MAX_N_FFT || hop_length * 2 != n_fft {
			return Err(DpdfError::new(format!(
				"Unsupported DPDFNet framing: n_fft={n_fft}, hop_length={hop_length}"
			)));
		}
		if state_size == 0 || state_size > MAX_STATE_SIZE {
			return Err(DpdfError::new(format!(
				"Unsupported DPDFNet state_size: {state_size}"
			)));
		}
		let resampler = match (model_sr, hop_length) {
			(48_000, 480) => None,
			(16_000, 160) => Some(Resampler3x::new()),
			_ => {
				return Err(DpdfError::new(format!(
					"Unsupported DPDFNet sample_rate={model_sr}, hop_length={hop_length} (expected 48000/480 or 16000/160)"
				)));
			}
		};

		let erb_init = parse_meta_f32_list(&meta, "erb_norm_init")?;
		let spec_init = parse_meta_f32_list(&meta, "spec_norm_init")?;
		drop(meta);
		if erb_init.len() + spec_init.len() > state_size {
			return Err(DpdfError::new(
				"DPDFNet normalization init vectors exceed state_size",
			));
		}

		let freq_bins = hop_length + 1;
		let stft = VorbisStft::new(n_fft)?;
		let mut denoiser = Self {
			session,
			model_sr,
			hop_length,
			freq_bins,
			state_size,
			erb_init,
			spec_init,
			state: vec![0.0; state_size],
			spec_in: vec![0.0; freq_bins * 2],
			stft,
			resampler,
			hop_16k_in: [0.0; 160],
			hop_16k_out: [0.0; 160],
		};
		denoiser.reset();
		Ok(denoiser)
	}

	pub const fn model_sample_rate(&self) -> u32 {
		self.model_sr
	}

	pub const fn hop_length(&self) -> usize {
		self.hop_length
	}

	/// Reset all recurrent, STFT/OLA, and resampler states back to model defaults.
	pub fn reset(&mut self) {
		self.state.fill(0.0);
		let n_erb = self.erb_init.len();
		let n_spec = self.spec_init.len();
		self.state[..n_erb].copy_from_slice(&self.erb_init);
		self.state[n_erb..n_erb + n_spec].copy_from_slice(&self.spec_init);
		self.stft.reset();
		if let Some(resampler) = &mut self.resampler {
			resampler.reset();
		}
	}

	fn run_model_hop(&mut self, in_hop: &[f32], out_hop: &mut [f32]) -> Result<(), DpdfError> {
		self.stft.analyze(in_hop, &mut self.spec_in);
		let spec_tensor =
			TensorRef::from_array_view(([1usize, 1, self.freq_bins, 2], &self.spec_in[..]))
				.map_err(|err| DpdfError::new(format!("Failed to bind spec tensor: {err}")))?;
		let state_tensor = TensorRef::from_array_view(([self.state_size], &self.state[..]))
			.map_err(|err| DpdfError::new(format!("Failed to bind state tensor: {err}")))?;

		let outputs = self
			.session
			.run(ort::inputs!["spec" => spec_tensor, "state_in" => state_tensor])
			.map_err(|err| DpdfError::new(format!("ONNX inference failed: {err}")))?;

		let (_, spec_e) = outputs["spec_e"]
			.try_extract_tensor::<f32>()
			.map_err(|err| DpdfError::new(format!("Failed to extract spec_e: {err}")))?;
		let (_, next_state) = outputs["state_out"]
			.try_extract_tensor::<f32>()
			.map_err(|err| DpdfError::new(format!("Failed to extract state_out: {err}")))?;
		if spec_e.len() != self.freq_bins * 2 || next_state.len() != self.state_size {
			return Err(DpdfError::new("Unexpected DPDFNet output tensor shape"));
		}

		self.state.copy_from_slice(next_state);
		self.stft.synthesize(spec_e, out_hop);
		Ok(())
	}

	/// Process one 10 ms 48 kHz mono hop in place. Sanitizes non-finite input and clamps output.
	pub fn process(&mut self, hop: &mut [f32; STREAM_HOP_SAMPLES]) {
		for sample in hop.iter_mut() {
			*sample = if sample.is_finite() {
				sample.clamp(-1.0, 1.0)
			} else {
				0.0
			};
		}

		let result = if self.resampler.is_some() {
			if let Some(resampler) = &mut self.resampler {
				resampler.decimate_480_to_160(hop, &mut self.hop_16k_in);
			}
			let in_16k = self.hop_16k_in;
			let mut out_16k = [0.0_f32; 160];
			let status = self.run_model_hop(&in_16k, &mut out_16k);
			if status.is_ok() {
				self.hop_16k_out = out_16k;
				if let Some(resampler) = &mut self.resampler {
					resampler.interpolate_160_to_480(&self.hop_16k_out, hop);
				}
			}
			status
		} else {
			let mut out_48k = [0.0_f32; STREAM_HOP_SAMPLES];
			let status = self.run_model_hop(hop, &mut out_48k);
			if status.is_ok() {
				hop.copy_from_slice(&out_48k);
			}
			status
		};

		if result.is_err() {
			// Pass sanitized input through on transient runtime failure rather than crashing voice.
			return;
		}
		for sample in hop.iter_mut() {
			*sample = if sample.is_finite() {
				sample.clamp(-1.0, 1.0)
			} else {
				0.0
			};
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn deterministic_noise(len: usize, seed: u64, amp: f32) -> Vec<f32> {
		let mut state = seed;
		(0..len)
			.map(|_| {
				// xorshift64*
				state ^= state >> 12;
				state ^= state << 25;
				state ^= state >> 27;
				let val = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
				let unit = ((val >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
				unit * amp
			})
			.collect()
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
	fn vorbis_stft_satisfies_cola_unity_reconstruction() {
		for n_fft in [320usize, 960] {
			let hop = n_fft / 2;
			let mut stft = VorbisStft::new(n_fft).unwrap();
			let input: Vec<f32> = (0..hop * 8)
				.map(|i| (i as f32 * 0.071).sin() * 0.4 + (i as f32 * 0.193).cos() * 0.25)
				.collect();
			let mut spec = vec![0.0_f32; (hop + 1) * 2];
			let mut out = vec![0.0_f32; input.len()];
			for (in_chunk, out_chunk) in input.chunks_exact(hop).zip(out.chunks_exact_mut(hop)) {
				stft.analyze(in_chunk, &mut spec);
				stft.synthesize(&spec, out_chunk);
			}
			// After the 1-hop overlap-add latency, reconstruction is exact unity.
			for i in hop..input.len() {
				let diff = (out[i] - input[i - hop]).abs();
				assert!(diff < 1e-5, "n_fft={n_fft} idx={i} diff={diff}");
			}
		}
	}

	#[test]
	fn resampler_48k_16k_roundtrip_preserves_speech_tone_and_resets_cleanly() {
		let mut resampler = Resampler3x::new();
		let mut out = Vec::new();
		let freq = 1_000.0_f32;
		for block in 0..20 {
			let mut hop = [0.0_f32; 480];
			for (i, slot) in hop.iter_mut().enumerate() {
				let t = (block * 480 + i) as f32 / 48_000.0;
				*slot = (2.0 * std::f32::consts::PI * freq * t).sin() * 0.5;
			}
			let mut down = [0.0_f32; 160];
			let mut up = [0.0_f32; 480];
			resampler.decimate_480_to_160(&hop, &mut down);
			resampler.interpolate_160_to_480(&down, &mut up);
			out.extend_from_slice(&up);
		}
		// Steady-state 1 kHz tone (well inside 8 kHz Nyquist) keeps ~unity energy and zero clicks.
		let steady = &out[480 * 4..];
		let expected_rms_db = 10.0 * (0.5_f64 * 0.5 * 0.5).log10();
		let actual_rms_db = rms_db(steady);
		assert!(
			(actual_rms_db - expected_rms_db).abs() < 0.5,
			"actual={actual_rms_db:.2} dB expected={expected_rms_db:.2} dB"
		);
		let max_step = steady
			.windows(2)
			.map(|w| (w[1] - w[0]).abs())
			.fold(0.0_f32, f32::max);
		assert!(max_step < 0.12, "unexpected discontinuity step={max_step}");

		// Reset produces identical output on replay.
		resampler.reset();
		let mut first_hop = [0.0_f32; 480];
		for (i, slot) in first_hop.iter_mut().enumerate() {
			let t = i as f32 / 48_000.0;
			*slot = (2.0 * std::f32::consts::PI * freq * t).sin() * 0.5;
		}
		let mut down = [0.0_f32; 160];
		let mut up = [0.0_f32; 480];
		resampler.decimate_480_to_160(&first_hop, &mut down);
		resampler.interpolate_160_to_480(&down, &mut up);
		assert_eq!(&up[..], &out[..480]);
	}

	#[test]
	fn missing_and_corrupt_models_fail_gracefully_without_panicking() {
		let missing = DpdfNet::load_from_path(Path::new("/nonexistent/dpdfnet_missing.onnx"));
		assert!(missing.is_err());

		let temp = std::env::temp_dir().join("serein_dpdfnet_corrupt_test.onnx");
		std::fs::write(&temp, b"not a valid onnx protobuf").unwrap();
		let corrupt = DpdfNet::load_from_path(&temp);
		let _ = std::fs::remove_file(&temp);
		assert!(corrupt.is_err());
	}

	#[test]
	fn onnx_models_attenuate_noise_sanitize_nonfinite_and_reset_deterministically() {
		for model in [DpdfModel::Hr48k, DpdfModel::Baseline16k] {
			let Some(path) = find_model_path(model) else {
				eprintln!("skipping live ONNX test for {model:?}: model file not installed");
				continue;
			};
			let mut denoiser = DpdfNet::load_from_path(&path).unwrap();
			let noise = deterministic_noise(STREAM_HOP_SAMPLES * 80, 0xC0FF_EE12_3456_789A, 0.12);

			// First pass on stationary white noise.
			let mut out_first = Vec::with_capacity(noise.len());
			let started = std::time::Instant::now();
			for chunk in noise.chunks_exact(STREAM_HOP_SAMPLES) {
				let mut hop: [f32; STREAM_HOP_SAMPLES] = chunk.try_into().unwrap();
				denoiser.process(&mut hop);
				assert!(
					hop.iter()
						.all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
				);
				out_first.extend_from_slice(&hop);
			}
			let avg_ms = started.elapsed().as_secs_f64() * 1000.0 / 80.0;
			// Evaluate after convergence (last 40 hops = 400 ms).
			let in_db = rms_db(&noise[STREAM_HOP_SAMPLES * 40..]);
			let out_db = rms_db(&out_first[STREAM_HOP_SAMPLES * 40..]);
			let attenuation_db = in_db - out_db;
			eprintln!(
				"DPDFNet {model:?}: attenuation={attenuation_db:.2} dB, avg={avg_ms:.3} ms/hop"
			);
			assert!(
				attenuation_db > 20.0,
				"{model:?}: expected >20 dB noise attenuation, got {attenuation_db:.2} dB (in={in_db:.2}, out={out_db:.2})"
			);

			// Feed NaN/Inf frame and verify finite bounded output.
			let mut bad = [f32::NAN; STREAM_HOP_SAMPLES];
			bad[0] = f32::INFINITY;
			bad[1] = f32::NEG_INFINITY;
			denoiser.process(&mut bad);
			assert!(
				bad.iter()
					.all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
			);

			// Reset and replay first 10 hops: must be bit-exact deterministic.
			denoiser.reset();
			let mut out_second = Vec::with_capacity(STREAM_HOP_SAMPLES * 10);
			for chunk in noise[..STREAM_HOP_SAMPLES * 10].chunks_exact(STREAM_HOP_SAMPLES) {
				let mut hop: [f32; STREAM_HOP_SAMPLES] = chunk.try_into().unwrap();
				denoiser.process(&mut hop);
				out_second.extend_from_slice(&hop);
			}
			assert_eq!(&out_second[..], &out_first[..STREAM_HOP_SAMPLES * 10]);
		}
	}
}
