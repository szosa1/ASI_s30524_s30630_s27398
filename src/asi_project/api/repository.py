from typing import Protocol

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from asi_project.api.database import Prediction


class PredictionRepository(Protocol):
    def save(
        self,
        payload: dict,
        label: int,
        probability: float,
        model_version: str,
    ) -> None: ...


class DisabledPredictionRepository:
    def save(
        self,
        payload: dict,
        label: int,
        probability: float,
        model_version: str,
    ) -> None:
        pass


class SqlPredictionRepository:
    def __init__(self, engine: Engine):
        self.engine = engine

    def save(
        self,
        payload: dict,
        label: int,
        probability: float,
        model_version: str,
    ) -> None:
        with Session(self.engine) as session:
            prediction = Prediction(
                payload=payload,
                label=label,
                probability=probability,
                model_version=model_version,
            )
            session.add(prediction)
            session.commit()
