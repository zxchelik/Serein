//! ScreenCaptureKit adapter. Frame access is the only unsafe operation.
#![allow(unsafe_code)]

use super::{
	MAX_FRAME_HEIGHT, MAX_FRAME_WIDTH, MAX_RAW_BYTES, MAX_SOURCE_HEIGHT, MAX_SOURCE_WIDTH,
	MAX_SOURCES, bounded_name,
};
use crate::screen::{RawFrame, Settings, Source, SourceId};
use screencapturekit::{
	cm::{CMSampleBufferExt, CMSampleBufferSCExt},
	content_sharing_picker::{
		SCContentSharingPicker,
		SCContentSharingPickerConfiguration,
		SCContentSharingPickerMode,
		// [serein-audio-fork] begin
		SCPickerEvent,
		SCPickerOutcome,
		SCPickerResult,
		SCPickerSubscription,
		// [serein-audio-fork] end
	},
	cv::CVPixelBufferLockFlags,
	prelude::*,
	stream::delegate_trait::SCStreamDelegateTrait,
};
use std::sync::{
	Arc,
	atomic::{AtomicBool, Ordering},
	mpsc::{self, SyncSender},
};

fn initialize() {
	static ONCE: std::sync::Once = std::sync::Once::new();
	ONCE.call_once(|| {
		// SAFETY: the no-argument bridge initializes CoreGraphics via CGMainDisplayID.
		unsafe { screencapturekit::ffi::sc_initialize_core_graphics() };
	});
}

pub(crate) fn sources() -> Result<Vec<Source>, &'static str> {
	if SCContentSharingPicker::is_available() {
		return Ok(vec![Source {
			id: SourceId::SystemPicker,
			name: "Choose with the macOS system picker".into(),
			width: 0,
			height: 0,
			refresh_hz: 0,
		}]);
	}
	initialize();
	let content = SCShareableContent::get().map_err(
		|_| "Screen sources are unavailable. Allow screen recording in System Settings, then refresh.",
	)?;
	let snapshot = content.snapshot().ok_or("Screen sources are unavailable")?;
	let mut sources = Vec::with_capacity(MAX_SOURCES);

	for display in snapshot.displays {
		let (Ok(width), Ok(height)) = (u32::try_from(display.width), u32::try_from(display.height))
		else {
			continue;
		};
		if width == 0 || height == 0 || width > MAX_SOURCE_WIDTH || height > MAX_SOURCE_HEIGHT {
			continue;
		}
		sources.push(Source {
			id: SourceId::Display(u64::from(display.display_id)),
			name: format!("Display {}", display.display_id),
			width,
			height,
			refresh_hz: 0,
		});
		if sources.len() == MAX_SOURCES {
			return Ok(sources);
		}
	}

	for window in snapshot.windows {
		let Some(title) = window.title.filter(|title| !title.trim().is_empty()) else {
			continue;
		};
		if !window.is_on_screen
			|| window.window_layer != 0
			|| !window.frame.size.width.is_finite()
			|| !window.frame.size.height.is_finite()
			|| window.frame.size.width <= 0.0
			|| window.frame.size.height <= 0.0
			|| window.frame.size.width > f64::from(MAX_SOURCE_WIDTH)
			|| window.frame.size.height > f64::from(MAX_SOURCE_HEIGHT)
		{
			continue;
		}
		let app = window
			.owning_app_index
			.and_then(|index| snapshot.applications.get(index))
			.map(|app| app.application_name.trim())
			.filter(|name| !name.is_empty());
		let name = app.map_or(title.clone(), |app| format!("{app} — {title}"));
		let (Ok(width), Ok(height)) = (
			u32::try_from(window.frame.size.width.round() as i64),
			u32::try_from(window.frame.size.height.round() as i64),
		) else {
			continue;
		};
		sources.push(Source {
			id: SourceId::Window(u64::from(window.window_id)),
			name: bounded_name(name),
			width,
			height,
			refresh_hz: 0,
		});
		if sources.len() == MAX_SOURCES {
			break;
		}
	}
	Ok(sources)
}

/// Wait for the picker until it answers, the deadline passes or any `stops` flag is set.
fn await_picker<T>(
	receiver: mpsc::Receiver<Result<T, &'static str>>,
	stops: &[&AtomicBool],
	deadline: std::time::Instant,
) -> Result<T, &'static str> {
	let stopped = || stops.iter().any(|stop| stop.load(Ordering::Acquire));
	loop {
		if stopped() {
			return Err("Screen sharing cancelled");
		}
		let remaining = deadline.saturating_duration_since(std::time::Instant::now());
		if remaining.is_zero() {
			return Err("Screen sharing picker timed out; share again to retry");
		}
		match receiver.recv_timeout(remaining.min(std::time::Duration::from_millis(20))) {
			Ok(result) => {
				return if stopped() {
					Err("Screen sharing cancelled")
				} else {
					result
				};
			}
			Err(mpsc::RecvTimeoutError::Timeout) => {}
			Err(mpsc::RecvTimeoutError::Disconnected) => {
				return Err("Screen sharing picker stopped");
			}
		}
	}
}

// [serein-audio-fork] begin
fn picker_configuration() -> Result<SCContentSharingPickerConfiguration, &'static str> {
	let mut config = SCContentSharingPickerConfiguration::try_new()
		.ok_or("The macOS sharing picker requires macOS 14 or newer")?;
	config.set_allowed_picker_modes(&[
		SCContentSharingPickerMode::SingleDisplay,
		SCContentSharingPickerMode::SingleWindow,
	]);
	config.set_allows_changing_selected_content(true);
	Ok(config)
}

fn valid_picker_dimensions(width: u32, height: u32, points_width: f64, points_height: f64) -> bool {
	width > 0
		&& height > 0
		&& width <= MAX_SOURCE_WIDTH
		&& height <= MAX_SOURCE_HEIGHT
		&& points_width.is_finite()
		&& points_height.is_finite()
		&& points_width > 0.0
		&& points_height > 0.0
}

fn validate_picker_result(picked: &SCPickerResult) -> Result<SCContentFilter, &'static str> {
	let (width, height) = picked.pixel_size();
	let (points_width, points_height) = picked.size();
	if !valid_picker_dimensions(width, height, points_width, points_height) {
		return Err("Selected screen or window is unavailable or too large");
	}
	Ok(picked.filter())
}

fn static_filter(source: SourceId) -> Result<SCContentFilter, &'static str> {
	match source {
		SourceId::Display(id) => {
			let content =
				SCShareableContent::get().map_err(|_| "Screen recording permission denied")?;
			let display = content
				.displays()
				.into_iter()
				.find(|display| u64::from(display.display_id()) == id)
				.ok_or("Selected display is no longer available")?;
			if display.width() > MAX_SOURCE_WIDTH || display.height() > MAX_SOURCE_HEIGHT {
				return Err("Selected display is too large to capture");
			}
			Ok(SCContentFilter::create()
				.with_display(&display)
				.with_excluding_windows(&[])
				.build())
		}
		SourceId::Window(id) => {
			let content =
				SCShareableContent::get().map_err(|_| "Screen recording permission denied")?;
			let window = content
				.windows()
				.into_iter()
				.find(|window| u64::from(window.window_id()) == id)
				.ok_or("Selected window is no longer available")?;
			let size = window.frame().size;
			if !window.is_on_screen()
				|| window.window_layer() != 0
				|| !size.width.is_finite()
				|| !size.height.is_finite()
				|| size.width <= 0.0
				|| size.height <= 0.0
				|| size.width > f64::from(MAX_SOURCE_WIDTH)
				|| size.height > f64::from(MAX_SOURCE_HEIGHT)
			{
				return Err("Selected window is unavailable or too large");
			}
			Ok(SCContentFilter::create().with_window(&window).build())
		}
		#[allow(unreachable_patterns)] // Portal may be absent from platform-scoped models.
		_ => Err("The desktop screen picker is available only on Linux"),
	}
}

fn stream_configuration(
	settings: Settings,
	capture_audio: bool,
) -> Result<SCStreamConfiguration, &'static str> {
	if settings.width == 0
		|| settings.height == 0
		|| settings.width > MAX_FRAME_WIDTH
		|| settings.height > MAX_FRAME_HEIGHT
		|| settings.fps == 0
	{
		return Err("Invalid screen capture settings");
	}
	let mut config = SCStreamConfiguration::new()
		.with_width(settings.width)
		.with_height(settings.height)
		.with_pixel_format(PixelFormat::BGRA)
		.with_preserves_aspect_ratio(true)
		.with_scales_to_fit(true)
		.with_shows_cursor(settings.cursor)
		.with_fps(settings.fps)
		.with_queue_depth(3);
	if capture_audio {
		// Serein's own playback is excluded so the call is not echoed into the stream.
		config = config
			.with_captures_audio(true)
			.with_sample_rate(48_000)
			.with_channel_count(2)
			.with_excludes_current_process_audio(true);
	}
	if !config.preserves_aspect_ratio() {
		return Err("Screen sharing requires macOS 14 or newer");
	}
	Ok(config)
}
// [serein-audio-fork] end

fn choose_with_system_picker(
	stop: &AtomicBool,
	teardown: &AtomicBool,
) -> Result<SCContentFilter, &'static str> {
	let config = picker_configuration()?; // [serein-audio-fork]
	let (send, receive) = mpsc::sync_channel(1);
	SCContentSharingPicker::show(&config, move |outcome| {
		let result = match outcome {
			SCPickerOutcome::Picked(result) => Ok(result),
			SCPickerOutcome::Cancelled => Err("Screen sharing cancelled"),
			SCPickerOutcome::Error(_) => Err("Could not open the macOS sharing picker"),
		};
		let _ = send.try_send(result);
	});
	let result = await_picker(
		receive,
		&[stop, teardown],
		std::time::Instant::now() + std::time::Duration::from_secs(120),
	);
	if result.is_err() {
		SCContentSharingPicker::deactivate();
	}
	let picked = result?;
	// [serein-audio-fork] begin
	let filter = validate_picker_result(&picked);
	if filter.is_err() {
		SCContentSharingPicker::deactivate();
	}
	filter
	// [serein-audio-fork] end
}

struct Handler {
	frames: SyncSender<RawFrame>,
	stop: Arc<AtomicBool>,
}

/// System audio as interleaved 48 kHz stereo `f32`, bounded per buffer and never stored.
struct AudioHandler {
	audio: tokio::sync::mpsc::Sender<crate::screen::AudioChunk>,
	stop: Arc<AtomicBool>,
	ready: Arc<AtomicBool>,
	audio_epoch: Arc<std::sync::atomic::AtomicU64>,
}

impl SCStreamOutputTrait for AudioHandler {
	fn did_output_sample_buffer(&self, sample: CMSampleBuffer, kind: SCStreamOutputType) {
		let epoch = self.audio_epoch.load(Ordering::Acquire);
		if kind != SCStreamOutputType::Audio
			|| self.stop.load(Ordering::Acquire)
			|| !self.ready.load(Ordering::Acquire)
			|| self.audio.capacity() == 0
		{
			return;
		}
		let Some(list) = sample.audio_buffer_list() else {
			return;
		};
		fn samples(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
			bytes
				.as_chunks::<4>()
				.0
				.iter()
				.map(|b| f32::from_ne_bytes(*b))
				.map(|s| {
					if s.is_finite() {
						s.clamp(-1.0, 1.0)
					} else {
						0.0
					}
				})
		}

		let interleaved: Vec<f32> = match list.num_buffers() {
			// Planar: one buffer per channel.
			2 => {
				let (Some(left), Some(right)) = (list.buffer(0), list.buffer(1)) else {
					return;
				};
				samples(left.data())
					.zip(samples(right.data()))
					.take(crate::screen::MAX_AUDIO_SAMPLES / 2)
					.flat_map(|(l, r)| [l, r])
					.collect()
			}
			1 => {
				let Some(buffer) = list.buffer(0) else {
					return;
				};
				if buffer.number_channels() == 2 {
					samples(buffer.data())
						.take(crate::screen::MAX_AUDIO_SAMPLES)
						.collect()
				} else {
					samples(buffer.data())
						.take(crate::screen::MAX_AUDIO_SAMPLES / 2)
						.flat_map(|s| [s, s])
						.collect()
				}
			}
			_ => return,
		};
		if interleaved.is_empty() || !interleaved.len().is_multiple_of(2) {
			return;
		}
		// A full queue drops audio rather than blocking the capture callback.
		if self.ready.load(Ordering::Acquire) && !self.stop.load(Ordering::Acquire) {
			let _ = self.audio.try_send(crate::screen::AudioChunk {
				samples: interleaved,
				epoch,
			});
		}
	}
}

impl SCStreamOutputTrait for Handler {
	fn did_output_sample_buffer(&self, sample: CMSampleBuffer, kind: SCStreamOutputType) {
		if kind != SCStreamOutputType::Screen
			|| self.stop.load(Ordering::Acquire)
			|| sample
				.frame_status()
				.is_some_and(|status| !status.has_content())
		{
			return;
		}
		let Some(pixel_buffer) = sample.pixel_buffer() else {
			self.stop.store(true, Ordering::Release);
			return;
		};
		let Ok(guard) = pixel_buffer.lock(CVPixelBufferLockFlags::READ_ONLY) else {
			self.stop.store(true, Ordering::Release);
			return;
		};
		let (buffer_width, buffer_height) = (guard.width(), guard.height());
		// ScreenCaptureKit draws a window of another shape into the corner of the configured
		// picture; keep only that content so the encoder letterboxes it centered.
		let (left, top, width, height) =
			content_pixels(sample.content_rect(), buffer_width, buffer_height);
		let Some(row_bytes) = width.checked_mul(4) else {
			self.stop.store(true, Ordering::Release);
			return;
		};
		let stride = guard.bytes_per_row();
		let Some(source_len) = stride.checked_mul(buffer_height) else {
			self.stop.store(true, Ordering::Release);
			return;
		};
		let Some(data_len) = row_bytes.checked_mul(height) else {
			self.stop.store(true, Ordering::Release);
			return;
		};
		if width == 0
			|| height == 0
			|| buffer_width > MAX_FRAME_WIDTH as usize
			|| buffer_height > MAX_FRAME_HEIGHT as usize
			|| stride < buffer_width * 4
			|| source_len > MAX_RAW_BYTES
			|| data_len > MAX_RAW_BYTES
		{
			self.stop.store(true, Ordering::Release);
			return;
		}

		// SAFETY: the read-only lock guard owns the pixel-buffer lock for this scope;
		// the crate returns a slice spanning its declared row stride and height.
		let Some(source) = (unsafe { guard.as_slice() }) else {
			self.stop.store(true, Ordering::Release);
			return;
		};
		if source.len() < source_len {
			self.stop.store(true, Ordering::Release);
			return;
		}
		let mut data = Vec::with_capacity(data_len);
		for row in source[..source_len]
			.chunks_exact(stride)
			.skip(top)
			.take(height)
		{
			data.extend_from_slice(&row[left * 4..][..row_bytes]);
		}
		let (Ok(width), Ok(height)) = (u32::try_from(width), u32::try_from(height)) else {
			self.stop.store(true, Ordering::Release);
			return;
		};
		let _ = self.frames.try_send(RawFrame {
			width,
			height,
			stride: row_bytes,
			data,
		});
	}
}

/// The frame's content rectangle in buffer pixels: left, top, width, height. Its units are
/// points, but `scalesToFit` makes the content span the picture along one axis, which gives
/// the points-to-pixels factor without trusting a separate display-scale attachment.
fn content_pixels(
	rect: Option<screencapturekit::cg::CGRect>,
	width: usize,
	height: usize,
) -> (usize, usize, usize, usize) {
	let full = (0, 0, width, height);
	let Some(rect) = rect else {
		return full;
	};
	let (x, y, w, h) = (
		rect.origin.x,
		rect.origin.y,
		rect.size.width,
		rect.size.height,
	);
	if width == 0
		|| height == 0
		|| ![x, y, w, h].iter().all(|value| value.is_finite())
		|| x < 0.0
		|| y < 0.0
		|| w <= 0.0
		|| h <= 0.0
	{
		return full;
	}
	let scale = (width as f64 / (x + w)).min(height as f64 / (y + h));
	let left = ((x * scale).round() as usize).min(width - 1);
	let top = ((y * scale).round() as usize).min(height - 1);
	(
		left,
		top,
		((w * scale).round() as usize).clamp(1, width - left),
		((h * scale).round() as usize).clamp(1, height - top),
	)
}

struct Delegate(Arc<AtomicBool>);

impl SCStreamDelegateTrait for Delegate {
	fn did_stop_with_error(&self, _error: screencapturekit::error::SCError) {
		self.0.store(true, Ordering::Release);
	}
}

struct PickerSession(bool);
impl Drop for PickerSession {
	fn drop(&mut self) {
		if self.0 {
			SCContentSharingPicker::deactivate();
		}
	}
}

// [serein-audio-fork] begin
pub(crate) enum PickerUpdate {
	Picked(Result<SCContentFilter, &'static str>),
	Cancelled,
	Failed(&'static str),
}
// [serein-audio-fork] end

pub(crate) struct Capture {
	// [serein-audio-fork] begin
	picker_observer: Option<SCPickerSubscription>,
	picker_updates: Option<mpsc::Receiver<PickerUpdate>>,
	capture_audio: bool,
	// [serein-audio-fork] end
	stream: SCStream,
	_system_picker: PickerSession,
}

impl Capture {
	pub(crate) fn start(
		settings: Settings,
		frames: SyncSender<RawFrame>,
		audio: Option<tokio::sync::mpsc::Sender<crate::screen::AudioChunk>>,
		stop: Arc<AtomicBool>,
		ready: Arc<AtomicBool>,
		audio_epoch: Arc<std::sync::atomic::AtomicU64>,
		teardown: Arc<AtomicBool>,
	) -> Result<Self, &'static str> {
		initialize();
		let capture_audio = audio.is_some(); // [serein-audio-fork]
		let config = stream_configuration(settings, capture_audio)?; // [serein-audio-fork]
		// Own the picker before selection so every later error/cancellation deactivates it.
		let system_picker = PickerSession(settings.source == SourceId::SystemPicker);
		let filter = match settings.source {
			SourceId::SystemPicker => choose_with_system_picker(&stop, &teardown)?,
			other => static_filter(other)?, // [serein-audio-fork]
		};
		if stop.load(Ordering::Acquire) {
			return Err("Screen sharing cancelled");
		}
		let mut stream = SCStream::new_with_delegate(&filter, &config, Delegate(stop.clone()));
		if stream
			.add_output_handler(
				Handler {
					frames,
					stop: stop.clone(),
				},
				SCStreamOutputType::Screen,
			)
			.is_none()
		{
			return Err("Screen capture frame callback could not be registered");
		}
		if let Some(audio) = audio
			&& stream
				.add_output_handler(
					AudioHandler {
						audio,
						stop: stop.clone(),
						ready,
						audio_epoch,
					},
					SCStreamOutputType::Audio,
				)
				.is_none()
		{
			return Err("System audio callback could not be registered");
		}
		if stop.load(Ordering::Acquire) {
			return Err("Screen sharing cancelled");
		}
		stream
			.start_capture()
			.map_err(|_| "Screen capture could not be started")?;
		// [serein-audio-fork] begin
		let (picker_observer, picker_updates) = if settings.source == SourceId::SystemPicker {
			let stream_id = stream.identity();
			let (picker_send, picker_receive) = mpsc::sync_channel(2);
			let subscription = SCContentSharingPicker::add_observer(move |event| match event {
				SCPickerEvent::Updated { result, stream }
					if stream.is_none_or(|id| id == stream_id) =>
				{
					let _ =
						picker_send.try_send(PickerUpdate::Picked(validate_picker_result(&result)));
				}
				SCPickerEvent::Cancelled { stream } if stream.is_none_or(|id| id == stream_id) => {
					let _ = picker_send.try_send(PickerUpdate::Cancelled);
				}
				SCPickerEvent::Failed(_) => {
					let _ = picker_send.try_send(PickerUpdate::Failed(
						"Could not open the macOS sharing picker",
					));
				}
				_ => {}
			});
			if subscription.is_active() {
				(Some(subscription), Some(picker_receive))
			} else {
				(None, None)
			}
		} else {
			(None, None)
		};
		Ok(Self {
			picker_observer,
			picker_updates,
			capture_audio,
			stream,
			_system_picker: system_picker,
		})
		// [serein-audio-fork] end
	}

	// [serein-audio-fork] begin
	pub(crate) fn update_configuration(&self, settings: Settings) -> Result<(), &'static str> {
		let config = stream_configuration(settings, self.capture_audio)?;
		self.stream
			.update_configuration(&config)
			.map_err(|_| "Could not update screen capture quality")
	}

	pub(crate) fn update_content_filter(
		&self,
		filter: &SCContentFilter,
	) -> Result<(), &'static str> {
		self.stream
			.update_content_filter(filter)
			.map_err(|_| "Could not switch the shared screen or window")
	}

	pub(crate) fn update_static_source(&self, source: SourceId) -> Result<(), &'static str> {
		let filter = static_filter(source)?;
		self.update_content_filter(&filter)
	}

	pub(crate) fn present_source_picker(&self) -> Result<(), &'static str> {
		if !self
			.picker_observer
			.as_ref()
			.is_some_and(SCPickerSubscription::is_active)
		{
			return Err("Could not open the macOS sharing picker");
		}
		if let Some(updates) = &self.picker_updates {
			while updates.try_recv().is_ok() {}
		}
		SCContentSharingPicker::present_for_stream(&self.stream);
		Ok(())
	}

	pub(crate) fn poll_picker_update(&self) -> Option<PickerUpdate> {
		self.picker_updates.as_ref()?.try_recv().ok()
	}
	// [serein-audio-fork] end
}

impl Drop for Capture {
	fn drop(&mut self) {
		let _ = self.stream.stop_capture();
	}
}

#[cfg(test)]
mod tests {
	use super::{
		MAX_SOURCE_HEIGHT, MAX_SOURCE_WIDTH, await_picker, content_pixels, picker_configuration,
		valid_picker_dimensions,
	};
	use screencapturekit::cg::CGRect;
	use screencapturekit::content_sharing_picker::{
		SCContentSharingPicker, SCContentSharingPickerMode,
	};
	use std::sync::{atomic::AtomicBool, mpsc};
	use std::time::{Duration, Instant};

	// [serein-audio-fork] begin
	#[test]
	fn picker_configuration_enables_live_content_switching() {
		if !SCContentSharingPicker::is_available() {
			return;
		}
		let config = picker_configuration().unwrap();
		assert!(config.allows_changing_selected_content());
		let modes = config.allowed_picker_modes();
		assert!(modes.contains(&SCContentSharingPickerMode::SingleDisplay));
		assert!(modes.contains(&SCContentSharingPickerMode::SingleWindow));
	}

	#[test]
	fn picker_dimension_validation_enforces_bounds() {
		assert!(valid_picker_dimensions(1920, 1080, 960.0, 540.0));
		assert!(!valid_picker_dimensions(0, 1080, 960.0, 540.0));
		assert!(!valid_picker_dimensions(
			MAX_SOURCE_WIDTH + 1,
			1080,
			960.0,
			540.0
		));
		assert!(!valid_picker_dimensions(
			1920,
			MAX_SOURCE_HEIGHT + 1,
			960.0,
			540.0
		));
		assert!(!valid_picker_dimensions(1920, 1080, f64::NAN, 540.0));
		assert!(!valid_picker_dimensions(1920, 1080, 960.0, 0.0));
	}
	// [serein-audio-fork] end

	#[test]
	fn system_picker_wait_is_bounded_and_rejects_results_after_teardown() {
		let (send, receive) = mpsc::sync_channel(1);
		send.send(Ok(42u8)).unwrap();
		assert_eq!(
			await_picker(
				receive,
				&[&AtomicBool::new(false)],
				Instant::now() + Duration::from_secs(1)
			),
			Ok(42)
		);
		let (send, receive) = mpsc::sync_channel(1);
		send.send(Ok(42u8)).unwrap();
		assert_eq!(
			await_picker(
				receive,
				&[&AtomicBool::new(true)],
				Instant::now() + Duration::from_secs(1)
			),
			Err("Screen sharing cancelled")
		);
		// Call teardown cancels a pending picker even while capture itself is still running.
		let (_send, receive) = mpsc::sync_channel::<Result<(), &'static str>>(1);
		assert_eq!(
			await_picker(
				receive,
				&[&AtomicBool::new(false), &AtomicBool::new(true)],
				Instant::now() + Duration::from_secs(60)
			),
			Err("Screen sharing cancelled")
		);
		let (_send, receive) = mpsc::sync_channel::<Result<(), &'static str>>(1);
		assert_eq!(
			await_picker(receive, &[&AtomicBool::new(false)], Instant::now()),
			Err("Screen sharing picker timed out; share again to retry")
		);
		let (send, receive) = mpsc::sync_channel::<Result<(), &'static str>>(1);
		drop(send);
		assert_eq!(
			await_picker(
				receive,
				&[&AtomicBool::new(false)],
				Instant::now() + Duration::from_secs(1)
			),
			Err("Screen sharing picker stopped")
		);
	}

	#[test]
	fn content_rect_maps_to_buffer_pixels_in_any_unit() {
		// A portrait window fitted into 1920x1080 at the corner, in Retina points and pixels.
		for (rect, expected) in [
			(CGRect::new(0.0, 0.0, 270.0, 540.0), (0, 0, 540, 1080)),
			(CGRect::new(0.0, 0.0, 540.0, 1080.0), (0, 0, 540, 1080)),
			// Already centered content keeps its offset.
			(CGRect::new(345.0, 0.0, 270.0, 540.0), (690, 0, 540, 1080)),
			(CGRect::new(0.0, 0.0, 960.0, 300.0), (0, 0, 1920, 600)),
		] {
			assert_eq!(content_pixels(Some(rect), 1920, 1080), expected);
		}
		for rect in [
			None,
			Some(CGRect::new(0.0, 0.0, 0.0, 10.0)),
			Some(CGRect::new(f64::NAN, 0.0, 1.0, 1.0)),
		] {
			assert_eq!(content_pixels(rect, 1920, 1080), (0, 0, 1920, 1080));
		}
	}
}
