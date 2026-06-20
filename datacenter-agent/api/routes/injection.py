"""
Injection API — allows injecting mock anomalies into the data stream.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()
_streamer = None

def init(streamer):
    global _streamer
    _streamer = streamer

class InjectionRequest(BaseModel):
    sensor_name: str
    value: float
    duration_ticks: int = 10

@router.post("/")
async def inject_anomaly(request: InjectionRequest):
    """
    Inject a custom value into the live sensor data stream for testing
    anomaly detection logic.
    """
    if _streamer is None:
        raise HTTPException(status_code=503, detail="Streamer not initialized")
    
    _streamer.inject_anomaly(
        sensor_name=request.sensor_name,
        value=request.value,
        duration_ticks=request.duration_ticks
    )
    
    return {
        "status": "success", 
        "message": f"Injected {request.sensor_name} = {request.value} for {request.duration_ticks} ticks"
    }
