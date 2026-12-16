"""
fusion — Four-Modality Multimodal Fusion package for AuraStream (Text, Image, Audio, Video).
"""

from fusion.adapters import (
    build_extracted_details_from_assessment,
    from_audio_classification,
    from_extracted_details,
    from_extracted_details_rows,
    from_image_extraction,
    from_text_extraction,
    from_video_input,
)
from fusion.engine import MultimodalFusionEngine
from fusion.normalizer import InvalidCategoryError, normalize_incident_category
from fusion.schemas import (
    FusionStatus,
    LocationConflict,
    LocationPrediction,
    ModalityConflict,
    ModalityEvidenceRecord,
    ModalityName,
    ModalityPrediction,
    ModalityStatus,
    UnifiedIncidentAssessment,
    VideoAggregationResult,
    VideoFramePrediction,
    VideoPredictionInput,
    VideoTemporalSegment,
)
from fusion.strategy import FusionStrategy, LateFusionStrategy
from fusion.validator import (
    CrossReportFusionError,
    InvalidModalityInputError,
    validate_modality_inputs,
)
from fusion.video import aggregate_video_frames, video_to_modality_prediction

__all__ = [
    "CrossReportFusionError",
    "FusionStatus",
    "FusionStrategy",
    "InvalidCategoryError",
    "InvalidModalityInputError",
    "LateFusionStrategy",
    "LocationConflict",
    "LocationPrediction",
    "ModalityConflict",
    "ModalityEvidenceRecord",
    "ModalityName",
    "ModalityPrediction",
    "ModalityStatus",
    "MultimodalFusionEngine",
    "UnifiedIncidentAssessment",
    "VideoAggregationResult",
    "VideoFramePrediction",
    "VideoPredictionInput",
    "VideoTemporalSegment",
    "aggregate_video_frames",
    "build_extracted_details_from_assessment",
    "from_audio_classification",
    "from_extracted_details",
    "from_extracted_details_rows",
    "from_image_extraction",
    "from_text_extraction",
    "from_video_input",
    "normalize_incident_category",
    "validate_modality_inputs",
    "video_to_modality_prediction",
]
