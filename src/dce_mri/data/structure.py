import multiprocessing
import os
import re
from typing import NamedTuple, cast

import pandas as pd
from tqdm import tqdm


def _load_patient_folder(row: pd.Series, directory: str, group_size: int = 1) -> "PatientFolder | None":
    """
    Load a patient folder based on the metadata row and directory.
    - Parameters:
        - row: A pandas Series containing metadata for a patient.
        - directory: The root directory where patient folders are located.
        - group_size: Ground truth image group size in `int`.
    - Returns: A PatientFolder instance or None if the folder does not exist.
    """
    # Extract patient and visit indices from the metadata row using regex
    patient_id_match = re.search(r'breastchemo(\d+)', cast(str, row["Subject #"]).lower())
    visit_id_match = re.search(r'v(\d+)', cast(str, row["Visit #"]).lower())

    # Skip this row if the patient or visit index could not be parsed
    if patient_id_match is None or visit_id_match is None:
        return None

    # Parse numeric values for patient and visit indices
    patient_idx = int(patient_id_match.group(1))
    visit_idx = int(visit_id_match.group(1))

    # Extract number of temporal points and slices per temporal point from the row
    num_tp = int(row["Time points"])

    # Construct the expected patient directory name (e.g., 'BC1_V2')
    patient_dir = f"BC{patient_idx}_V{visit_idx}"
    patient_path = os.path.join(directory, patient_dir)

    # Skip if the patient directory does not exist
    if not os.path.exists(patient_path):
        return None

    # List all image files in the patient directory
    image_files = [f for f in os.listdir(patient_path) if os.path.isfile(os.path.join(patient_path, f))]
    slices_per_tp = len(image_files) // num_tp

    # Create and return a PatientFolder instance with the gathered information
    return PatientFolder(directory=patient_path, image_files=image_files, num_tp=num_tp, slices_per_tp=slices_per_tp, current_img_group=group_size)


class PatientSample(NamedTuple):
    directory: str
    """The directory of the patient sample."""
    image_path: "str | list[str]"
    """The path to the image file or a list of image files for grouped temporal points."""
    previous_sample: "PatientSample | None" = None
    """The previous sample in the sequence."""
    next_sample: "PatientSample | None" = None
    """The next sample in the sequence."""

    @property
    def paths(self) -> list[str]:
        """Get full path(s) as a list regardless of grouping."""
        if isinstance(self.image_path, list):
            return [os.path.join(self.directory, p) for p in self.image_path]
        return [os.path.join(self.directory, self.image_path)]


class PatientFolder:
    """
    Represents a patient folder containing DICOM images.

    - Properties:
        - directory: Directory of the patient folder in `str`.
        - image_files: A `list` of DICOM image files in the folder in `str`.
        - num_tp: Number of temporal points in `int`.
        - slices_per_tp: Number of slices per temporal point in `int`.
        - current_img_group: Ground truth image group size in `int`.
    """
    current_img_group: int
    """The ground truth image group size."""
    directory: str
    """The directory of the patient folder."""
    image_files: list[str]
    """List of DICOM image files in the patient folder."""
    num_tp: int
    """Number of temporal points in the patient folder."""
    slices_per_tp: int
    """Number of slices per temporal point in the patient folder."""

    def __init__(self, directory: str, image_files: list[str], num_tp: int, slices_per_tp: int = 0, *, current_img_group: int = 1):
        """
        Initialize a PatientFolder instance.

        - Parameters:
            - directory: The directory of the patient folder in `str`.
            - image_files: List of DICOM image files in the patient folder in `list[str]`.
            - num_tp: Number of temporal points in the patient folder in `int`.
            - slices_per_tp: Number of slices per temporal point in the patient folder in `int`.
            - current_img_group: The ground truth image group size in `int`.
        """
        self.current_img_group = current_img_group
        self.directory = directory
        self.image_files = image_files
        self.num_tp = num_tp
        self.slices_per_tp = slices_per_tp

    def __getitem__(self, index: int) -> PatientSample:
        """
        Get the image file at the specified index.

        - Parameters:
            - index: The index of the image file in `int`.

        - Returns: A `PatientSample` instance containing the directory and image path.
        """
        # Determine the first temporal point index for the group (centered window)
        half = self.current_img_group // 2
        first_idx = index - half * self.slices_per_tp
        last_exclusive = first_idx + self.current_img_group * self.slices_per_tp

        # Collect current group within bounds stepping by temporal points
        current_imgs: list[str] = [self.image_files[i] for i in range(first_idx, last_exclusive, self.slices_per_tp) if 0 <= i < len(self.image_files)]

        # Previous temporal point (just before the first one of the group)
        prev_idx = first_idx - self.slices_per_tp
        previous_img = self.image_files[prev_idx] if 0 <= prev_idx < len(self.image_files) else None

        # Next temporal point (just after the last one of the group)
        next_idx = last_exclusive
        next_img = self.image_files[next_idx] if 0 <= next_idx < len(self.image_files) else None

        return PatientSample(
            directory=self.directory,
            image_path=current_imgs if current_imgs else self.image_files[index],
            previous_sample=PatientSample(directory=self.directory, image_path=previous_img) if previous_img else None,
            next_sample=PatientSample(directory=self.directory, image_path=next_img) if next_img else None,
        )

    def __len__(self) -> int:
        """
        Get the number of image files in the patient folder.

        - Returns: The number of image files in `int`.
        """
        # Valid temporal centers require one TP before and after the grouped window
        valid_temporal_points = max(0, self.num_tp - self.current_img_group - 1)
        return valid_temporal_points * self.slices_per_tp

    def __repr__(self) -> str:
        """
        Get a string representation of the PatientFolder instance.

        - Returns: A `str` representation of the patient folder.
        """
        return f"PatientFolder(directory={self.directory})"


class DatasetFolder:
    """
    Represents a dataset folder containing multiple patient folders.

    - Properties:
        - directory: A `str` representing the directory of the dataset folder.
        - patient_folders: A `list` of `PatientFolder` instances representing the patient folders in the dataset.
    """
    directory: str
    """The directory of the dataset folder."""
    patient_folders: list[PatientFolder]
    """List of patient folders in the dataset."""

    def __init__(self, directory: str, patient_folders: list[PatientFolder]) -> None:
        """
        Initialize a DatasetFolder instance.

        - Parameters:
            - directory: The directory of the dataset folder in `str`.
            - patient_folders: List of `PatientFolder` instances in `list[PatientFolder]`.
        """
        self.directory = directory
        self.patient_folders = patient_folders

    def __getitem__(self, index: int) -> PatientFolder:
        """
        Get the patient folder at the specified index.

        - Parameters:
            - index: The index of the patient folder in `int`.

        - Returns: A `PatientFolder` instance at the specified index.
        """
        return self.patient_folders[index]

    def __len__(self) -> int:
        """
        Get the number of patient folders in the dataset.

        - Returns: The number of patient folders in `int`.
        """
        return len(self.patient_folders)

    def __repr__(self) -> str:
        """
        Get a string representation of the DatasetFolder instance.

        - Returns: A `str` representation of the dataset folder.
        """
        return f"DatasetFolder(directory={self.directory}, num_patients={len(self.patient_folders)})"

    @property
    def samples(self) -> list[PatientSample]:
        """
        Get a list of all patient samples in the dataset.

        - Returns: A `list` of `PatientSample` instances.
        """
        samples = []
        for patient_folder in self.patient_folders:
            for i in range(len(patient_folder)):
                sample = patient_folder[i]
                samples.append(sample)
        return samples

    @classmethod
    def from_directory(cls, directory: str, meta_file: str, num_workers: int | None = None, *, group_size: int = 1) -> "DatasetFolder":
        """
        Create a DatasetFolder instance from a directory.

        - Parameters:
            - directory: The directory of the dataset folder in `str`.
            - meta_file: The path to the metadata file in `str`.
            - num_workers: Number of worker processes to use in multiprocessing. If None, uses all available CPUs.
            - group_size: Ground truth image group size in `int`.
        - Returns: A `DatasetFolder` instance.
        """
        # read the metadata file
        meta_data = pd.read_csv(meta_file)
        meta_data.dropna(subset=["No. of Slice", "Time points"], inplace=True)

        # load patient folders in parallel
        with multiprocessing.Pool(processes=num_workers) as pool:
            patient_folders = list(tqdm(
                pool.starmap(_load_patient_folder, [(row, directory, group_size) for _, row in meta_data.iterrows()]),
                total=len(meta_data),
                desc="Loading patient folders"
            ))
        patient_folders = [folder for folder in patient_folders if folder is not None]

        # Create the dataset instance
        return cls(directory=directory, patient_folders=patient_folders)
