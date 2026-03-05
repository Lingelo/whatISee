import asyncio
import uuid
from pathlib import Path

from ultralytics import YOLO

from app.config import settings
from app.models.schemas import TrainRequest, TrainStatus


class TrainerService:
    def __init__(self):
        self.tasks: dict[str, TrainStatus] = {}
        self._running: dict[str, asyncio.Task] = {}

    def start_training(self, request: TrainRequest) -> TrainStatus:
        task_id = str(uuid.uuid4())[:8]
        status = TrainStatus(
            task_id=task_id,
            status="pending",
            total_epochs=request.epochs,
        )
        self.tasks[task_id] = status

        loop = asyncio.get_event_loop()
        self._running[task_id] = loop.run_in_executor(
            None, self._train_sync, task_id, request
        )
        return status

    def _train_sync(self, task_id: str, request: TrainRequest) -> None:
        status = self.tasks[task_id]
        status.status = "running"

        try:
            model = YOLO(request.model_base)

            # Ultralytics training with callbacks for progress tracking
            def on_train_epoch_end(trainer):
                status.epoch = trainer.epoch + 1
                status.metrics = {
                    "box_loss": round(float(trainer.loss_items[0]), 4),
                    "cls_loss": round(float(trainer.loss_items[1]), 4),
                }

            model.add_callback("on_train_epoch_end", on_train_epoch_end)

            results = model.train(
                data=request.dataset_path,
                epochs=request.epochs,
                imgsz=request.imgsz,
                batch=request.batch,
                project=str(settings.models_dir / "runs"),
                name=request.name,
                exist_ok=True,
            )

            # Copy best model to pretrained dir
            best_path = Path(results.save_dir) / "weights" / "best.pt"
            if best_path.exists():
                dest = settings.models_dir / f"{request.name}_best.pt"
                import shutil
                shutil.copy2(best_path, dest)

            status.status = "completed"
            status.metrics["best_model"] = str(dest) if best_path.exists() else ""
            if hasattr(results, "results_dict"):
                status.metrics.update(
                    {k: round(v, 4) for k, v in results.results_dict.items()}
                )

        except Exception as e:
            status.status = "failed"
            status.metrics["error"] = str(e)

    def get_status(self, task_id: str) -> TrainStatus | None:
        return self.tasks.get(task_id)

    def list_tasks(self) -> list[TrainStatus]:
        return list(self.tasks.values())


trainer_service = TrainerService()
