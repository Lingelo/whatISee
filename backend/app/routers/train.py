from fastapi import APIRouter

from app.models.schemas import TrainRequest, TrainStatus
from app.services.trainer import trainer_service

router = APIRouter(prefix="/train", tags=["training"])


@router.post("/start", response_model=TrainStatus)
async def start_training(request: TrainRequest):
    return trainer_service.start_training(request)


@router.get("/status/{task_id}", response_model=TrainStatus | None)
async def get_training_status(task_id: str):
    status = trainer_service.get_status(task_id)
    if not status:
        from fastapi import HTTPException

        raise HTTPException(404, "Training task not found")
    return status


@router.get("/tasks", response_model=list[TrainStatus])
async def list_training_tasks():
    return trainer_service.list_tasks()
