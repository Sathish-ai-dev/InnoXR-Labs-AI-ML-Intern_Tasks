import base64
import cv2
import numpy as np
import json
import asyncio
from fastapi import APIRouter, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, FileResponse
from backend.config.config import settings, logger
from backend.app.pipeline import PersonAnalysisPipeline
from backend.app.database.database import (
    list_all_persons,
    fetch_person_details,
    memory_db
)

router = APIRouter(prefix="/api/v1")
pipeline = PersonAnalysisPipeline()

@router.post("/detect")
async def detect_persons(file: UploadFile = File(...)):
    """
    HTTP endpoint to process a single uploaded image.
    Returns detected persons metadata and annotations.
    """
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image file format")
            
        metadata, annotated_frame = await pipeline.process_frame(frame, camera_id="api_upload", draw_annotations=True)
        
        # Encode annotated image back to base64
        _, buffer = cv2.imencode(".jpg", annotated_frame)
        annotated_base64 = base64.b64encode(buffer).decode("utf-8")
        
        return JSONResponse(content={
            "persons": metadata,
            "annotated_image": f"data:image/jpeg;base64,{annotated_base64}"
        })
    except Exception as e:
        logger.error(f"Error processing image upload: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/persons")
async def get_persons():
    """Returns a list of all registered persons and total count."""
    persons = await list_all_persons()
    return {
        "total_persons": len(persons),
        "persons": persons
    }

@router.get("/person/{person_id}")
async def get_person(person_id: str):
    """Returns detailed information of a specific person."""
    details = await fetch_person_details(person_id)
    if not details:
        raise HTTPException(status_code=404, detail=f"Person {person_id} not found")
        
    # Get tracking history if available
    history = []
    if "sqlite" in settings.DATABASE_URL or settings.MOCK_INFERENCE:
        # Filter from memory DB for mock runs
        history = [event for event in memory_db.tracking_history if event["person_id"] == person_id]
        # Make timestamps JSON-serializable
        for event in history:
            if isinstance(event["timestamp"], (datetime.date, datetime.datetime)):
                event["timestamp"] = event["timestamp"].isoformat()
    else:
        # Standard tracking history can be fetched from DB (using database query)
        from backend.app.database.database import async_session, TrackingHistory, select
        try:
            async with async_session() as session:
                result = await session.execute(
                    select(TrackingHistory)
                    .where(TrackingHistory.person_id == person_id)
                    .order_by(TrackingHistory.timestamp.desc())
                )
                events = result.scalars().all()
                history = [
                    {
                        "camera_id": e.camera_id,
                        "timestamp": e.timestamp.isoformat()
                    }
                    for e in events
                ]
        except Exception as e:
            logger.error(f"Failed to fetch tracking history: {e}")

    details_dict = dict(details)
    # Ensure datetime object serialization
    for k, v in details_dict.items():
        if isinstance(v, (datetime.date, datetime.datetime)):
            details_dict[k] = v.isoformat()

    details_dict["history"] = history
    return details_dict

import datetime # Local import for fallback date checks

@router.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    WebSocket endpoint for real-time video streaming.
    Supports dual-mode:
      1. Server-side capture: streams webcam or local file to client.
      2. Client-side push: client sends image buffers, server returns annotated images.
    """
    await websocket.accept()
    logger.info("WebSocket connection established for streaming.")
    
    # Try server-side video source
    video_source_val = settings.VIDEO_SOURCE
    # Try converting to integer index for local webcam (e.g. 0)
    try:
        video_source_val = int(video_source_val)
    except ValueError:
        pass  # keep it as string path if not integer
        
    cap = None
    if isinstance(video_source_val, int) or (isinstance(video_source_val, str) and video_source_val != "0"):
        try:
            cap = cv2.VideoCapture(video_source_val)
            if not cap.isOpened():
                logger.warning(f"Could not open server-side video source {video_source_val}. Falling back to Client-side push mode.")
                cap = None
        except Exception as e:
            logger.error(f"Error opening camera source: {e}. Switching to Client-side push mode.")
            cap = None

    try:
        if cap is not None:
            # Server-side streaming mode
            logger.info("Starting Server-side Video Capture Stream.")
            while True:
                ret, frame = cap.read()
                if not ret:
                    # If video file ended, restart it
                    if isinstance(video_source_val, str):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        await asyncio.sleep(0.1)
                        continue
                
                # Downscale frame for performance
                h, w = frame.shape[:2]
                if w > 640:
                    scale = 640 / w
                    frame = cv2.resize(frame, (640, int(h * scale)))

                metadata, annotated_frame = await pipeline.process_frame(frame, camera_id="server_feed", draw_annotations=True)
                
                # Encode frame to JPEG
                _, buffer = cv2.imencode(".jpg", annotated_frame)
                frame_base64 = base64.b64encode(buffer).decode("utf-8")
                
                # Send frame and data
                await websocket.send_json({
                    "annotated_image": f"data:image/jpeg;base64,{frame_base64}",
                    "persons": metadata
                })
                # FPS throttle
                await asyncio.sleep(0.04) # ~25 FPS
                
        else:
            # Client-side push mode (Client sends frames, Server processes)
            logger.info("Waiting for Client-side frame pushes.")
            while True:
                # Wait for frames pushed by client (could be json or binary)
                message = await websocket.receive_text()
                data = json.loads(message)
                
                # Read base64 image data
                img_data_str = data.get("image")
                if not img_data_str:
                    continue
                    
                # Split off "data:image/jpeg;base64," if present
                if "," in img_data_str:
                    img_data_str = img_data_str.split(",")[1]
                    
                img_bytes = base64.b64decode(img_data_str)
                nparr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is not None:
                    metadata, annotated_frame = await pipeline.process_frame(frame, camera_id="client_push", draw_annotations=True)
                    
                    # Encode to JPEG and return
                    _, buffer = cv2.imencode(".jpg", annotated_frame)
                    frame_base64 = base64.b64encode(buffer).decode("utf-8")
                    
                    await websocket.send_json({
                        "annotated_image": f"data:image/jpeg;base64,{frame_base64}",
                        "persons": metadata
                    })
                    
    except WebSocketDisconnect:
        logger.info("WebSocket streaming client disconnected.")
    except Exception as e:
        logger.error(f"WebSocket processing error: {e}")
    finally:
        if cap is not None:
            cap.release()
            logger.info("Video capture released.")


@router.get("/download/summary")
async def download_summary():
    """
    Endpoint to download the generated project summary Word document.
    """
    import os
    summary_path = os.path.abspath("Person_Identification_System_Summary.docx")
    if not os.path.exists(summary_path):
        raise HTTPException(
            status_code=404,
            detail="Summary file 'Person_Identification_System_Summary.docx' not found. "
                   "Run python scratch/generate_summary.py first."
        )
    return FileResponse(
        path=summary_path,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename="Person_Identification_System_Summary.docx"
    )

