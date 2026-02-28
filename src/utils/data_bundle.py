"""
Data container types and ZenML materializers for the CIFAR-10 pipeline.

DataBundle   – a (x, y) pair used for train_data / test_data / preprocessed splits.
RawDataset   – the full four-array dataset returned by ingest_data.
"""

import os
from dataclasses import dataclass

import numpy as np
from zenml.enums import ArtifactType
from zenml.materializers.base_materializer import BaseMaterializer


# ─── Data containers ──────────────────────────────────────────────────────────

@dataclass
class DataBundle:
    """Paired (x, y) numpy arrays – one split."""
    x: np.ndarray
    y: np.ndarray


@dataclass
class RawDataset:
    """Full four-array dataset straight from ingest_data."""
    x_train: np.ndarray
    y_train: np.ndarray
    x_test:  np.ndarray
    y_test:  np.ndarray


# ─── Materializers ────────────────────────────────────────────────────────────

class DataBundleMaterializer(BaseMaterializer):
    """Persist DataBundle as a compressed .npz file."""
    ASSOCIATED_TYPES = (DataBundle,)
    ASSOCIATED_ARTIFACT_TYPE = ArtifactType.DATA

    def load(self, data_type: type) -> DataBundle:
        npz = np.load(os.path.join(self.uri, "bundle.npz"))
        return DataBundle(x=npz["x"], y=npz["y"])

    def save(self, data: DataBundle) -> None:
        os.makedirs(self.uri, exist_ok=True)
        np.savez(
            os.path.join(self.uri, "bundle.npz"),
            x=data.x, y=data.y,
        )


class RawDatasetMaterializer(BaseMaterializer):
    """Persist RawDataset as a compressed .npz file."""
    ASSOCIATED_TYPES = (RawDataset,)
    ASSOCIATED_ARTIFACT_TYPE = ArtifactType.DATA

    def load(self, data_type: type) -> RawDataset:
        npz = np.load(os.path.join(self.uri, "raw.npz"))
        return RawDataset(
            x_train=npz["x_train"], y_train=npz["y_train"],
            x_test=npz["x_test"],   y_test=npz["y_test"],
        )

    def save(self, data: RawDataset) -> None:
        os.makedirs(self.uri, exist_ok=True)
        np.savez(
            os.path.join(self.uri, "raw.npz"),
            x_train=data.x_train, y_train=data.y_train,
            x_test=data.x_test,   y_test=data.y_test,
        )
