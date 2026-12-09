//! Smart GOP stream-copy export planner.
//!
//! [`analyze_smart_copy`] walks the active video tracks of a [`Sequence`] and partitions the
//! timeline into contiguous [`SmartSpan`] ranges:
//!
//! - [`SmartSpan::StreamCopy`] — a single unmodified video clip whose source codec and resolution
//!   already match the export target (speed `1.0`, forward, no frame hold, no enabled non-intrinsic
//!   effects or modified intrinsics, no overlapping transitions, no adjustment layers or upper
//!   video layers covering it). Packets in this range can be remuxed directly without decoding or
//!   re-encoding.
//! - [`SmartSpan::ReEncode`] — any range that requires compositing, transitions, adjustment layers,
//!   effects, speed/reverse changes, colour management, or codec/resolution conversion.

use std::fmt;

use filmcraft_media::MediaKind;
use filmcraft_project::{ClipId, ItemId, ItemKind, MediaClip, MediaRef, Project, Sequence, Track, TrackItem};
use filmcraft_time::Tick;
use serde::{Deserialize, Serialize};

/// Why a timeline span cannot be stream-copied and must be re-encoded.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReEncodeReason {
    /// No active video clip covers this range (black gap).
    EmptyGap,
    /// Two or more enabled video layers overlap (compositing required).
    MultipleVideoLayers,
    /// An enabled adjustment layer covers this range.
    AdjustmentLayer,
    /// An active video transition overlaps this range.
    Transition,
    /// Source is not a local video file (nested sequence, graphic, still, generator, or offline).
    NonMediaSource,
    /// Source codec differs from the target export codec.
    CodecMismatch,
    /// Source resolution differs from the target export dimensions.
    ResolutionMismatch,
    /// Clip uses non-1.0 speed, reverse playback, or a frame hold.
    SpeedOrReverse,
    /// Clip has enabled video effects, masks, or modified intrinsic transforms/opacity.
    EffectsApplied,
    /// Non-plain sequence colour pipeline or footage colour-space override requires processing.
    ColorManagement,
}

impl fmt::Display for ReEncodeReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::EmptyGap => "empty timeline gap",
            Self::MultipleVideoLayers => "multiple video layers",
            Self::AdjustmentLayer => "adjustment layer",
            Self::Transition => "overlapping transition",
            Self::NonMediaSource => "non-media or offline source",
            Self::CodecMismatch => "codec conversion required",
            Self::ResolutionMismatch => "resolution scaling required",
            Self::SpeedOrReverse => "speed change, reverse, or frame hold",
            Self::EffectsApplied => "video effects or modified intrinsics",
            Self::ColorManagement => "colour management pipeline",
        };
        f.write_str(label)
    }
}

/// One contiguous timeline range classified for smart stream-copy export.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SmartSpan {
    /// Compressed video packets can be copied directly from `source_item` starting at `source_in`.
    StreamCopy {
        start: Tick,
        duration: Tick,
        clip_id: ClipId,
        source_item: ItemId,
        source_in: Tick,
        codec: String,
    },
    /// Frames must be decoded, composited/processed, and re-encoded.
    ReEncode {
        start: Tick,
        duration: Tick,
        reason: ReEncodeReason,
    },
}

impl SmartSpan {
    pub fn start(&self) -> Tick {
        match self {
            Self::StreamCopy { start, .. } | Self::ReEncode { start, .. } => *start,
        }
    }

    pub fn duration(&self) -> Tick {
        match self {
            Self::StreamCopy { duration, .. } | Self::ReEncode { duration, .. } => *duration,
        }
    }

    pub fn end(&self) -> Tick {
        self.start() + self.duration()
    }

    pub fn is_stream_copy(&self) -> bool {
        matches!(self, Self::StreamCopy { .. })
    }
}

/// Complete smart stream-copy export plan for a sequence.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmartCopyPlan {
    pub spans: Vec<SmartSpan>,
    pub total_duration: Tick,
    pub stream_copy_duration: Tick,
    pub re_encode_duration: Tick,
}

impl SmartCopyPlan {
    /// Fraction of the sequence timeline eligible for direct GOP stream copy (`0.0..=1.0`).
    pub fn stream_copy_ratio(&self) -> f64 {
        if self.total_duration.0 <= 0 {
            return 0.0;
        }
        (self.stream_copy_duration.0 as f64 / self.total_duration.0 as f64).clamp(0.0, 1.0)
    }

    /// Estimated export speedup factor from stream-copying unmodified spans:
    /// `1.0 / (1.0 - 0.92 * ratio)`.
    pub fn estimated_speedup(&self) -> f64 {
        let ratio = self.stream_copy_ratio();
        1.0 / (1.0 - 0.92 * ratio)
    }

    /// Number of contiguous stream-copy spans.
    pub fn stream_copy_span_count(&self) -> usize {
        self.spans.iter().filter(|s| s.is_stream_copy()).count()
    }

    /// Number of contiguous re-encode spans.
    pub fn re_encode_span_count(&self) -> usize {
        self.spans.iter().filter(|s| !s.is_stream_copy()).count()
    }

    /// Whether the entire non-empty sequence can be stream-copied without re-encoding.
    pub fn is_full_stream_copy(&self) -> bool {
        self.total_duration.0 > 0 && self.re_encode_duration.0 == 0
    }
}

/// Analyze `seq` against the export target (`target_codec`, `target_w`×`target_h`) and classify
/// every contiguous range as [`SmartSpan::StreamCopy`] or [`SmartSpan::ReEncode`].
pub fn analyze_smart_copy(seq: &Sequence, project: &Project, target_codec: &str, target_w: u32, target_h: u32) -> SmartCopyPlan {
    let total_duration = seq.duration();
    if total_duration.0 <= 0 {
        return SmartCopyPlan::default();
    }

    let events = collect_event_points(seq, total_duration);
    let mut spans: Vec<SmartSpan> = Vec::new();
    let mut stream_copy_ticks: i64 = 0;
    let mut re_encode_ticks: i64 = 0;

    for pair in events.windows(2) {
        let (t0, t1) = (pair[0], pair[1]);
        let duration = t1 - t0;
        if duration.0 <= 0 {
            continue;
        }
        let span = classify_interval(seq, project, t0, duration, target_codec, target_w, target_h);
        if span.is_stream_copy() {
            stream_copy_ticks = stream_copy_ticks.saturating_add(duration.0);
        } else {
            re_encode_ticks = re_encode_ticks.saturating_add(duration.0);
        }
        push_coalesced(&mut spans, span);
    }

    SmartCopyPlan {
        spans,
        total_duration,
        stream_copy_duration: Tick(stream_copy_ticks),
        re_encode_duration: Tick(re_encode_ticks),
    }
}

fn collect_event_points(seq: &Sequence, total_duration: Tick) -> Vec<Tick> {
    let mut events = vec![Tick::ZERO, total_duration];
    for track in seq.video_tracks.iter().filter(|t| t.enabled) {
        for item in track.items.iter().filter(|i| i.enabled) {
            events.push(item.start.clamp(Tick::ZERO, total_duration));
            events.push(item.end().clamp(Tick::ZERO, total_duration));
        }
        for tr in &track.transitions {
            events.push(tr.start.clamp(Tick::ZERO, total_duration));
            events.push(tr.end().clamp(Tick::ZERO, total_duration));
        }
    }
    events.sort_unstable();
    events.dedup();
    events
}

fn classify_interval(
    seq: &Sequence,
    project: &Project,
    t0: Tick,
    duration: Tick,
    target_codec: &str,
    target_w: u32,
    target_h: u32,
) -> SmartSpan {
    if !seq.settings.color.is_plain() {
        return SmartSpan::ReEncode { start: t0, duration, reason: ReEncodeReason::ColorManagement };
    }

    let mut active_items: Vec<&TrackItem> = Vec::new();
    for track in seq.video_tracks.iter().filter(|t| t.enabled) {
        if has_transition_at(track, t0) {
            return SmartSpan::ReEncode { start: t0, duration, reason: ReEncodeReason::Transition };
        }
        if let Some(item) = active_item_at(track, t0) {
            if is_adjustment_layer(project, item) {
                return SmartSpan::ReEncode { start: t0, duration, reason: ReEncodeReason::AdjustmentLayer };
            }
            active_items.push(item);
        }
    }

    let Some(&clip) = active_items.first() else {
        return SmartSpan::ReEncode { start: t0, duration, reason: ReEncodeReason::EmptyGap };
    };
    if active_items.len() > 1 {
        return SmartSpan::ReEncode { start: t0, duration, reason: ReEncodeReason::MultipleVideoLayers };
    }

    match check_clip_stream_copy(clip, project, target_codec, target_w, target_h) {
        Ok(codec) => {
            let source_in = clip.source_in + (t0 - clip.start);
            SmartSpan::StreamCopy {
                start: t0,
                duration,
                clip_id: clip.id,
                source_item: clip.item,
                source_in,
                codec,
            }
        }
        Err(reason) => SmartSpan::ReEncode { start: t0, duration, reason },
    }
}

fn check_clip_stream_copy(
    clip: &TrackItem,
    project: &Project,
    target_codec: &str,
    target_w: u32,
    target_h: u32,
) -> std::result::Result<String, ReEncodeReason> {
    if (clip.speed - 1.0).abs() > 1e-6 || clip.reverse || clip.frame_hold.is_some() {
        return Err(ReEncodeReason::SpeedOrReverse);
    }
    if has_enabled_video_effects(clip) {
        return Err(ReEncodeReason::EffectsApplied);
    }
    let Some(media) = resolve_media_clip(project, clip.item) else {
        return Err(ReEncodeReason::NonMediaSource);
    };
    if media.offline || media.info.kind != MediaKind::Movie || !matches!(media.media, MediaRef::File { .. }) {
        return Err(ReEncodeReason::NonMediaSource);
    }
    if media.interpret.color_space.is_some() {
        return Err(ReEncodeReason::ColorManagement);
    }
    let Some(video) = &media.info.video else {
        return Err(ReEncodeReason::NonMediaSource);
    };
    if video.width != target_w || video.height != target_h {
        return Err(ReEncodeReason::ResolutionMismatch);
    }
    if !codecs_match(&video.codec, target_codec) {
        return Err(ReEncodeReason::CodecMismatch);
    }
    Ok(video.codec.clone())
}

fn has_transition_at(track: &Track, t: Tick) -> bool {
    track.transitions.iter().any(|tr| tr.start <= t && t < tr.end())
}

fn active_item_at(track: &Track, t: Tick) -> Option<&TrackItem> {
    track.items.iter().find(|i| i.enabled && i.start <= t && t < i.end())
}

fn is_adjustment_layer(project: &Project, item: &TrackItem) -> bool {
    project.item(item.item).is_some_and(|pi| matches!(pi.kind, ItemKind::AdjustmentLayer { .. }))
}

fn has_enabled_video_effects(clip: &TrackItem) -> bool {
    let non_intrinsic = clip.effects.iter().any(|e| e.enabled && e.def().is_some_and(|d| !d.intrinsic));
    non_intrinsic || clip.scale_to_frame || clip.has_opacity_masks() || clip.has_modified_intrinsics()
}

fn resolve_media_clip(project: &Project, item_id: ItemId) -> Option<&MediaClip> {
    match &project.item(item_id)?.kind {
        ItemKind::Media(m) => Some(m),
        ItemKind::Subclip { parent, .. } => project.item(*parent)?.as_media(),
        _ => None,
    }
}

fn canonical_codec(codec: &str) -> String {
    let cleaned: String = codec.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect();
    match cleaned.as_str() {
        "h264" | "avc" | "avc1" | "avc3" | "x264" => "h264".into(),
        "h265" | "hevc" | "hvc1" | "hev1" | "x265" => "hevc".into(),
        "av1" | "av01" => "av1".into(),
        "vp9" | "vp09" => "vp9".into(),
        "prores" | "apcn" | "apch" | "apcs" | "apco" | "ap4h" | "ap4x" => "prores".into(),
        _ => cleaned,
    }
}

fn codecs_match(source: &str, target: &str) -> bool {
    let a = canonical_codec(source);
    let b = canonical_codec(target);
    !a.is_empty() && a == b
}

fn push_coalesced(spans: &mut Vec<SmartSpan>, next: SmartSpan) {
    if let Some(prev) = spans.last_mut() {
        match (prev, &next) {
            (
                SmartSpan::ReEncode { start: ps, duration: pd, reason: pr },
                SmartSpan::ReEncode { start: ns, duration: nd, reason: nr },
            ) if pr == nr && *ps + *pd == *ns => {
                *pd = *pd + *nd;
                return;
            }
            (
                SmartSpan::StreamCopy { start: ps, duration: pd, clip_id: pc, source_item: pi, source_in: psi, codec: pco },
                SmartSpan::StreamCopy { start: ns, duration: nd, clip_id: nc, source_item: ni, source_in: nsi, codec: nco },
            ) if pc == nc && pi == ni && pco == nco && *ps + *pd == *ns && *psi + *pd == *nsi => {
                *pd = *pd + *nd;
                return;
            }
            _ => {}
        }
    }
    spans.push(next);
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_color::ColorInfo;
    use filmcraft_media::{MediaInfo, VideoStreamInfo};
    use filmcraft_project::{Interpretation, Label, SequenceSettings, TrackKind, Transition, TransitionAlign, TransitionId, find_effect};
    use filmcraft_time::{FrameRate, TICKS_PER_SECOND};

    fn make_media_item(project: &mut Project, codec: &str, w: u32, h: u32, secs: i64) -> ItemId {
        let info = MediaInfo {
            name: "clip.mp4".into(),
            kind: MediaKind::Movie,
            duration: Tick(secs * TICKS_PER_SECOND),
            video: Some(VideoStreamInfo {
                width: w,
                height: h,
                frame_rate: FrameRate::FPS_24,
                par: (1, 1),
                codec: codec.into(),
                pixel_format: "yuv420p".into(),
                color: ColorInfo::default(),
                has_alpha: false,
                bitrate: Some(20_000_000),
                hdr: None,
                color_assumed: None,
            }),
            audio_streams: Vec::new(),
            container: "mp4".into(),
            start_timecode: None,
            file_size: Some(1_000_000),
        };
        let mc = MediaClip {
            media: MediaRef::File { path: "/tmp/clip.mp4".into() },
            info,
            interpret: Interpretation::default(),
            mark_in: None,
            mark_out: None,
            markers: Vec::new(),
            offline: false,
            proxy: None,
            identity: None,
        };
        project.add_item("clip", Label::Iris, ItemKind::Media(Box::new(mc)), None)
    }

    fn make_clip(id: u64, item: ItemId, start_s: i64, dur_s: i64) -> TrackItem {
        TrackItem {
            id: ClipId(id),
            item,
            name: format!("clip-{id}"),
            label: Label::Iris,
            custom_label_color: None,
            start: Tick(start_s * TICKS_PER_SECOND),
            duration: Tick(dur_s * TICKS_PER_SECOND),
            source_in: Tick::ZERO,
            speed: 1.0,
            reverse: false,
            enabled: true,
            link: None,
            group: None,
            effects: Vec::new(),
            markers: Vec::new(),
            gain_db: 0.0,
            frame_hold: None,
            scale_to_frame: false,
            essential: None,
            multicam: None,
            time_interpolation: Default::default(),
            maintain_pitch: false,
            hold_filters: false,
            field_options: None,
            source_channels: Vec::new(),
            audio_stream: 0,
            graphic: None,
        }
    }

    fn make_sequence(v_tracks: Vec<Track>) -> Sequence {
        Sequence {
            settings: SequenceSettings::default(),
            video_tracks: v_tracks,
            audio_tracks: Vec::new(),
            markers: Vec::new(),
            mark_in: None,
            mark_out: None,
            work_area: None,
            start_timecode: 0,
            master_volume_db: 0.0,
            master_effects: Vec::new(),
            master_mixer: Default::default(),
            submix_tracks: Vec::new(),
            caption_tracks: Vec::new(),
            multicam: None,
            merged: None,
            split: Default::default(),
        }
    }

    #[test]
    fn full_stream_copy_single_unmodified_clip() {
        let mut project = Project::new("test");
        let item = make_media_item(&mut project, "H.264", 1920, 1080, 10);
        let mut v1 = Track::new(filmcraft_project::TrackId(1), TrackKind::Video, "V1".into());
        v1.items.push(make_clip(10, item, 0, 10));
        let seq = make_sequence(vec![v1]);

        let plan = analyze_smart_copy(&seq, &project, "h264", 1920, 1080);
        assert!(plan.is_full_stream_copy());
        assert_eq!(plan.spans.len(), 1);
        assert!((plan.stream_copy_ratio() - 1.0).abs() < 1e-9);
        assert!((plan.estimated_speedup() - (1.0 / 0.08)).abs() < 1e-6);
    }

    #[test]
    fn splits_around_transition_and_upper_layer() {
        let mut project = Project::new("test");
        let item = make_media_item(&mut project, "avc1", 1920, 1080, 20);
        let mut v1 = Track::new(filmcraft_project::TrackId(1), TrackKind::Video, "V1".into());
        v1.items.push(make_clip(10, item, 0, 5));
        v1.items.push(make_clip(11, item, 5, 5));
        v1.transitions.push(Transition {
            id: TransitionId(20),
            effect: find_effect("cross_dissolve").unwrap().instance(),
            start: Tick(4 * TICKS_PER_SECOND),
            duration: Tick(2 * TICKS_PER_SECOND),
            from: Some(ClipId(10)),
            to: Some(ClipId(11)),
            align: TransitionAlign::CenterAtCut,
            reverse: false,
        });

        let mut v2 = Track::new(filmcraft_project::TrackId(2), TrackKind::Video, "V2".into());
        v2.items.push(make_clip(12, item, 8, 2));

        let seq = make_sequence(vec![v1, v2]);
        let plan = analyze_smart_copy(&seq, &project, "h264", 1920, 1080);

        // [0..4] copy, [4..6] transition, [6..8] copy, [8..10] multi-layer
        assert_eq!(plan.spans.len(), 4);
        assert!(plan.spans[0].is_stream_copy());
        assert_eq!(plan.spans[0].duration(), Tick(4 * TICKS_PER_SECOND));
        assert!(matches!(plan.spans[1], SmartSpan::ReEncode { reason: ReEncodeReason::Transition, .. }));
        assert!(plan.spans[2].is_stream_copy());
        assert_eq!(plan.spans[2].duration(), Tick(2 * TICKS_PER_SECOND));
        assert!(matches!(plan.spans[3], SmartSpan::ReEncode { reason: ReEncodeReason::MultipleVideoLayers, .. }));
        assert!((plan.stream_copy_ratio() - 0.6).abs() < 1e-9);
    }

    #[test]
    fn reencodes_speed_effect_and_codec_mismatch() {
        let mut project = Project::new("test");
        let h264 = make_media_item(&mut project, "h264", 1920, 1080, 10);
        let hevc = make_media_item(&mut project, "hevc", 1920, 1080, 10);

        let mut c1 = make_clip(10, h264, 0, 2);
        c1.speed = 2.0;

        let mut c2 = make_clip(11, h264, 2, 2);
        c2.effects.push(find_effect("brightness_contrast").unwrap().instance());

        let c3 = make_clip(12, hevc, 4, 2);

        let mut v1 = Track::new(filmcraft_project::TrackId(1), TrackKind::Video, "V1".into());
        v1.items.extend([c1, c2, c3]);
        let seq = make_sequence(vec![v1]);

        let plan = analyze_smart_copy(&seq, &project, "h264", 1920, 1080);
        assert_eq!(plan.stream_copy_ratio(), 0.0);
        assert!((plan.estimated_speedup() - 1.0).abs() < 1e-9);
        assert!(matches!(plan.spans[0], SmartSpan::ReEncode { reason: ReEncodeReason::SpeedOrReverse, .. }));
        assert!(matches!(plan.spans[1], SmartSpan::ReEncode { reason: ReEncodeReason::EffectsApplied, .. }));
        assert!(matches!(plan.spans[2], SmartSpan::ReEncode { reason: ReEncodeReason::CodecMismatch, .. }));
    }
}
