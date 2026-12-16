"""
fusion/video.py — Temporal Video Interface and Frame-to-Video Aggregation Logic.

Responsibilities:
  - Preserve per-frame timestamps and classifications (`frame_predictions_preserved`).
  - Quarantine missing, unreadable, or corrupted frames without fabricating events.
  - Deduplicate repeated or near-identical consecutive frames into temporal event segments
    so repeated frames of the same incident are NOT counted as independent incidents.
  - Aggregate casualty counts using MAX across frames (never summing across frames).
  - Produce a `ModalityPrediction` (`modality='video'`) consumable by the fusion engine.

Note: AuraStream currently has no native video decoder/inference pipeline. This module
implements the validated interface and deterministic temporal aggregation logic cleanly
without pretending real video model weights or inference exist.
"""
from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
from typing import Optional

from fusion.normalizer import (
    InvalidCategoryError,
    clean_optional_text,
    clean_urgency_cues,
    enforce_report_invariants,
    normalize_incident_category,
)
from fusion.schemas import (
    LocationPrediction,
    ModalityName,
    ModalityPrediction,
    ModalityStatus,
    VideoAggregationResult,
    VideoFramePrediction,
    VideoPredictionInput,
    VideoTemporalSegment,
)
from shared.schemas import IncidentType

DEFAULT_DEDUP_WINDOW_SECS = 3.0
DEFAULT_EVIDENCE_SIMILARITY_THRESHOLD = 0.80


def _normalized_evidence_key(text: Optional[str]) -> str:
    cleaned = clean_optional_text(text)
    if not cleaned:
        return ""
    return " ".join(cleaned.lower().split())


def _frames_are_near_duplicate(
    prev_frame: VideoFramePrediction,
    prev_type: IncidentType,
    prev_is_report: bool,
    curr_frame: VideoFramePrediction,
    curr_type: IncidentType,
    curr_is_report: bool,
    *,
    dedup_window_secs: float,
    similarity_threshold: float,
) -> bool:
    """
    Determine whether `curr_frame` represents the same ongoing visual scene as `prev_frame`.
    """
    if prev_type != curr_type or prev_is_report != curr_is_report:
        return False

    time_gap = abs(curr_frame.timestamp_secs - prev_frame.timestamp_secs)
    if time_gap > dedup_window_secs:
        return False

    if prev_frame.perceptual_hash and curr_frame.perceptual_hash:
        if prev_frame.perceptual_hash == curr_frame.perceptual_hash:
            return True

    ev1 = _normalized_evidence_key(prev_frame.visual_evidence)
    ev2 = _normalized_evidence_key(curr_frame.visual_evidence)
    if not ev1 and not ev2:
        return True
    if ev1 == ev2:
        return True
    if ev1 and ev2:
        return SequenceMatcher(None, ev1, ev2).ratio() >= similarity_threshold
    return False


def _merge_locations(locations: list[LocationPrediction]) -> tuple[Optional[LocationPrediction], bool]:
    """
    Merge frame-level or video-level locations cleanly, flagging intra-video conflicts
    if distinct coordinates (>5 km apart) or incompatible text locations appear.
    """
    valid_locs = [loc for loc in locations if loc and loc.has_any_location()]
    if not valid_locs:
        return None, False

    from incident_fusion.spatiotemporal import calculate_distance_km

    coords = [(loc.lat, loc.lon) for loc in valid_locs if loc.has_coordinates()]
    texts = [loc.location_text for loc in valid_locs if loc.location_text]

    conflict = False
    if len(coords) >= 2:
        lat0, lon0 = coords[0]
        for lat_i, lon_i in coords[1:]:
            if calculate_distance_km(lat0, lon0, lat_i, lon_i) > 5.0:
                conflict = True
                break

    if not conflict and len(texts) >= 2:
        norm_texts = [" ".join(t.lower().split()) for t in texts]
        base = norm_texts[0]
        for other in norm_texts[1:]:
            if base not in other and other not in base and SequenceMatcher(None, base, other).ratio() < 0.6:
                conflict = True
                break

    if conflict:
        return None, True

    chosen_text = texts[0] if texts else None
    chosen_lat, chosen_lon = coords[0] if coords else (None, None)
    return LocationPrediction(location_text=chosen_text, lat=chosen_lat, lon=chosen_lon), False


def aggregate_video_frames(
    video_input: VideoPredictionInput,
    *,
    dedup_window_secs: float = DEFAULT_DEDUP_WINDOW_SECS,
    similarity_threshold: float = DEFAULT_EVIDENCE_SIMILARITY_THRESHOLD,
) -> VideoAggregationResult:
    """
    Temporally aggregate frame-level predictions into a deduplicated video-level result.

    Guarantees:
      - Frames are sorted chronologically by `(timestamp_secs, frame_index)` and preserved.
      - Unreadable/corrupted/missing frames are tracked and excluded without hallucinating events.
      - Repeated or near-identical consecutive frames collapse into a single `VideoTemporalSegment`.
      - `people_affected` uses `max()` across frames/segments, never `sum()`.
      - Video-level category voting counts distinct temporal segments, not raw frames.
    """
    ordered_frames = sorted(
        video_input.frames,
        key=lambda f: (f.timestamp_secs, f.frame_index),
    )

    unreadable_indices: list[int] = []
    valid_entries: list[tuple[VideoFramePrediction, IncidentType, bool, list[str]]] = []
    reason_codes: list[str] = []

    for frame in ordered_frames:
        if frame.status != "ok":
            unreadable_indices.append(frame.frame_index)
            continue

        try:
            norm_type = normalize_incident_category(frame.incident_type)
        except InvalidCategoryError:
            unreadable_indices.append(frame.frame_index)
            if "INVALID_FRAME_CATEGORY_IGNORED" not in reason_codes:
                reason_codes.append("INVALID_FRAME_CATEGORY_IGNORED")
            continue

        is_rep, norm_type, norm_cues = enforce_report_invariants(
            is_report=frame.is_report,
            incident_type=norm_type,
            urgency_cues=frame.urgency_cues,
        )
        valid_entries.append((frame, norm_type, is_rep, norm_cues))

    total_frames = len(ordered_frames)
    valid_frames = len(valid_entries)
    unreadable_frames = len(unreadable_indices)

    if valid_frames == 0:
        reason_codes.append("VIDEO_NO_VALID_FRAMES" if total_frames > 0 else "VIDEO_EMPTY_FRAMES")
        return VideoAggregationResult(
            report_id=video_input.report_id,
            video_id=video_input.video_id,
            status=ModalityStatus.insufficient_evidence,
            is_report=False,
            incident_type=IncidentType.none,
            total_frames=total_frames,
            valid_frames=0,
            unreadable_frames=unreadable_frames,
            unreadable_frame_indices=unreadable_indices,
            distinct_segment_count=0,
            duplicate_frames_suppressed=0,
            temporal_span_secs=0.0,
            segments=[],
            frame_predictions_preserved=ordered_frames,
            aggregated_evidence=[],
            people_affected=None,
            urgency_cues=[],
            location=video_input.location,
            reason_codes=reason_codes,
        )

    # Collapse repeated / near-identical frames into temporal segments
    segments: list[VideoTemporalSegment] = []
    last_frame: VideoFramePrediction | None = None
    last_type: IncidentType | None = None
    last_rep: bool | None = None

    for frame, norm_type, is_rep, norm_cues in valid_entries:
        ev_text = clean_optional_text(frame.visual_evidence)
        if (
            last_frame is not None
            and last_type is not None
            and last_rep is not None
            and _frames_are_near_duplicate(
                last_frame,
                last_type,
                last_rep,
                frame,
                norm_type,
                is_rep,
                dedup_window_secs=dedup_window_secs,
                similarity_threshold=similarity_threshold,
            )
        ):
            seg = segments[-1]
            seg.end_timestamp_secs = max(seg.end_timestamp_secs, frame.timestamp_secs)
            seg.frame_indices.append(frame.frame_index)
            seg.frame_count += 1
            if ev_text and ev_text not in seg.visual_evidence:
                seg.visual_evidence.append(ev_text)
            if frame.people_affected is not None:
                seg.people_affected_max = (
                    frame.people_affected
                    if seg.people_affected_max is None
                    else max(seg.people_affected_max, frame.people_affected)
                )
            seg.urgency_cues = clean_urgency_cues(seg.urgency_cues + norm_cues)
        else:
            segments.append(
                VideoTemporalSegment(
                    segment_id=len(segments),
                    start_timestamp_secs=frame.timestamp_secs,
                    end_timestamp_secs=frame.timestamp_secs,
                    frame_indices=[frame.frame_index],
                    frame_count=1,
                    incident_type=norm_type,
                    is_report=is_rep,
                    visual_evidence=[ev_text] if ev_text else [],
                    people_affected_max=frame.people_affected,
                    urgency_cues=norm_cues,
                    representative_confidence=(
                        frame.confidence if frame.confidence_is_calibrated else None
                    ),
                )
            )
        last_frame = frame
        last_type = norm_type
        last_rep = is_rep

    duplicate_suppressed = valid_frames - len(segments)
    if duplicate_suppressed > 0:
        reason_codes.append("VIDEO_DUPLICATE_FRAMES_SUPPRESSED")
    if unreadable_frames > 0:
        reason_codes.append("VIDEO_PARTIAL_UNREADABLE_FRAMES")

    temporal_span = max(
        0.0,
        ordered_frames[-1].timestamp_secs - ordered_frames[0].timestamp_secs,
    )

    # Vote across distinct temporal segments (never raw duplicate frame count)
    positive_segments = [s for s in segments if s.is_report and s.incident_type != IncidentType.none]
    if not positive_segments:
        reason_codes.append("VIDEO_NO_INCIDENT_EVIDENCE")
        merged_loc, loc_conflict = _merge_locations(
            ([video_input.location] if video_input.location else [])
            + [f.location for f, _, _, _ in valid_entries if f.location]
        )
        return VideoAggregationResult(
            report_id=video_input.report_id,
            video_id=video_input.video_id,
            status=ModalityStatus.available,
            is_report=False,
            incident_type=IncidentType.none,
            total_frames=total_frames,
            valid_frames=valid_frames,
            unreadable_frames=unreadable_frames,
            unreadable_frame_indices=unreadable_indices,
            distinct_segment_count=len(segments),
            duplicate_frames_suppressed=duplicate_suppressed,
            temporal_span_secs=round(temporal_span, 4),
            segments=segments,
            frame_predictions_preserved=ordered_frames,
            aggregated_evidence=[],
            people_affected=None,
            urgency_cues=[],
            location=merged_loc,
            location_conflict_within_video=loc_conflict,
            reason_codes=reason_codes,
        )

    segs_by_cat: dict[IncidentType, list[VideoTemporalSegment]] = defaultdict(list)
    for seg in positive_segments:
        segs_by_cat[seg.incident_type].append(seg)

    def _category_rank(item: tuple[IncidentType, list[VideoTemporalSegment]]) -> tuple[int, float, int]:
        cat, cat_segs = item
        distinct_segs = len(cat_segs)
        evidence_richness = sum(
            len(s.visual_evidence) + len(s.urgency_cues) + (1 if s.people_affected_max else 0)
            for s in cat_segs
        )
        # Prefer specific disaster categories over generic `other` on exact segment ties
        specificity = 1 if cat != IncidentType.other else 0
        return (distinct_segs, float(evidence_richness), specificity)

    ranked = sorted(segs_by_cat.items(), key=_category_rank, reverse=True)
    top_cat, top_segs = ranked[0]
    if len(ranked) > 1 and len(ranked[1][1]) == len(top_segs):
        reason_codes.append("VIDEO_INTERNAL_SEGMENT_CONFLICT")

    all_evidence: list[str] = []
    all_cues: list[str] = []
    max_people: Optional[int] = None
    for seg in positive_segments:
        for ev in seg.visual_evidence:
            if ev not in all_evidence:
                all_evidence.append(ev)
        all_cues.extend(seg.urgency_cues)
        if seg.people_affected_max is not None:
            max_people = (
                seg.people_affected_max
                if max_people is None
                else max(max_people, seg.people_affected_max)
            )

    merged_loc, loc_conflict = _merge_locations(
        ([video_input.location] if video_input.location else [])
        + [f.location for f, _, _, _ in valid_entries if f.location]
    )
    if loc_conflict:
        reason_codes.append("VIDEO_INTERNAL_LOCATION_CONFLICT")

    return VideoAggregationResult(
        report_id=video_input.report_id,
        video_id=video_input.video_id,
        status=ModalityStatus.available,
        is_report=True,
        incident_type=top_cat,
        total_frames=total_frames,
        valid_frames=valid_frames,
        unreadable_frames=unreadable_frames,
        unreadable_frame_indices=unreadable_indices,
        distinct_segment_count=len(segments),
        duplicate_frames_suppressed=duplicate_suppressed,
        temporal_span_secs=round(temporal_span, 4),
        segments=segments,
        frame_predictions_preserved=ordered_frames,
        aggregated_evidence=all_evidence,
        people_affected=max_people,
        urgency_cues=clean_urgency_cues(all_cues),
        location=merged_loc,
        location_conflict_within_video=loc_conflict,
        reason_codes=reason_codes,
    )


def video_to_modality_prediction(
    video_input: VideoPredictionInput,
    *,
    dedup_window_secs: float = DEFAULT_DEDUP_WINDOW_SECS,
) -> tuple[ModalityPrediction, VideoAggregationResult]:
    """Aggregate `VideoPredictionInput` and convert it into a `ModalityPrediction`."""
    agg = aggregate_video_frames(video_input, dedup_window_secs=dedup_window_secs)
    evidence_str = "; ".join(agg.aggregated_evidence) if agg.aggregated_evidence else None
    prediction = ModalityPrediction(
        report_id=video_input.report_id,
        modality=ModalityName.video,
        source_id=video_input.video_id,
        status=agg.status,
        is_report=agg.is_report,
        incident_type=agg.incident_type,
        raw_category=agg.incident_type.value,
        confidence=None,  # Do not fabricate video-level confidence when uncalibrated
        confidence_type="none",
        confidence_is_calibrated=False,
        location=agg.location,
        people_affected=agg.people_affected,
        urgency_cues=agg.urgency_cues,
        evidence_text=evidence_str,
        timestamp=video_input.captured_at,
        model=video_input.model,
        prompt_version=video_input.prompt_version,
        metadata={
            "video_id": video_input.video_id,
            "total_frames": agg.total_frames,
            "valid_frames": agg.valid_frames,
            "unreadable_frames": agg.unreadable_frames,
            "distinct_segment_count": agg.distinct_segment_count,
            "duplicate_frames_suppressed": agg.duplicate_frames_suppressed,
            "temporal_span_secs": agg.temporal_span_secs,
            "location_conflict_within_video": agg.location_conflict_within_video,
            **video_input.processing_metadata,
        },
    )
    return prediction, agg
