from src.datamodules.base import BaseDataModule
from src.datasets.partnet import PartNetMobility


class PartNetMobilityDataModule(BaseDataModule):
    """DataModule for the PartNetMobility dataset.

    Relies entirely on BaseDataModule for prepare_data/setup logic.
    Any extra kwargs (e.g. label_mapping_file) are forwarded to the
    dataset via **self.kwargs.
    """
    _DATASET_CLASS = PartNetMobility
    _MINIDATASET_CLASS = None