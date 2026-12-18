"""
FastAPI router for AuraStream Multimodal Classification endpoints.
"""

from typing import Optional
from fastapi import APIRouter, File, Form, UploadFile, status

from multimodal.schemas import (
    AudioClassificationResult,
    ModalityPrediction,
    MultimodalDecisionResponse,
    VideoClassificationResult,
)
from multimodal.service import MultimodalService

router = APIRouter(prefix="/api/v1/classify", tags=["Multimodal Classification"])
_service = MultimodalService()


@router.post("/image", response_model=ModalityPrediction, status_code=status.HTTP_200_OK)
async def classify_image_endpoint(file: UploadFile = File(...)):
    data = await file.read()
    return _service.classify_image(data, filename=file.filename or "image.jpg")


@router.post("/audio", response_model=AudioClassificationResult, status_code=status.HTTP_200_OK)
async def classify_audio_endpoint(file: UploadFile = File(...)):
    data = await file.read()
    return _service.classify_audio(data, filename=file.filename or "audio.wav")


@router.post("/video", response_model=VideoClassificationResult, status_code=status.HTTP_200_OK)
async def classify_video_endpoint(file: UploadFile = File(...)):
    data = await file.read()
    return _service.classify_video(data, filename=file.filename or "video.mp4")


@router.post("/multimodal", response_model=MultimodalDecisionResponse, status_code=status.HTTP_200_OK)
async def classify_multimodal_endpoint(
    report_id: str = Form("multimodal-001"),
    text: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    video: Optional[UploadFile] = File(None),
):
    img_bytes = await image.read() if image is not None else None
    aud_bytes = await audio.read() if audio is not None else None
    vid_bytes = await video.read() if video is not None else None

    return _service.classify_multimodal(
        report_id=report_id,
        text=text,
        image_bytes=img_bytes,
        image_filename=image.filename if image and image.filename else "image.jpg",
        audio_bytes=aud_bytes,
        audio_filename=audio.filename if audio and audio.filename else "audio.wav",
        video_bytes=vid_bytes,
        video_filename=video.filename if video and video.filename else "video.mp4",
    )
