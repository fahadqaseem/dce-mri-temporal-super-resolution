from monai.transforms.compose import Compose
from monai.transforms.intensity.array import ScaleIntensity
from monai.transforms.io.array import LoadImage
from monai.transforms.spatial.array import Resize
from monai.transforms.utility.array import EnsureChannelFirst, ToTensor
from torch import device
from torchmanager.data import Dataset
from torchmanager_core import devices, torch, view
from torchmanager_core.typing import cast

from .structure import DatasetFolder, PatientSample


def sample_slices(folder: DatasetFolder, sampled_slices_per_tp: int, *, start_slice_idx: int | None = None) -> list[PatientSample]:
    """
    Sampling slices from dataset folder. Center slices around each temporal point if `start_slice_idx` is not provided.

    - Parameters:
        - folder: The dataset folder containing patient folders in `DatasetFolder`.
        - sampled_slices_per_tp: The number of slices to sample per temporal point in `int`.
    - Returns: A list of `PatientSample` instances.
    """
    # initialize samples
    samples: list[PatientSample] = []

    # iterate through each patient folder
    for patient_folder in view.tqdm(folder.patient_folders, desc="Sampling slices"):
        # iterate through each temporal point
        for tp in range(1, patient_folder.num_tp - 1):
            # calculate the start and center indices for sampling
            start_idx = tp * patient_folder.slices_per_tp

            # calculate the start and end indices for sampling
            if start_slice_idx is not None:
                start_idx += start_slice_idx
                end_idx = start_idx + sampled_slices_per_tp
            else:
                center_idx = start_idx + patient_folder.slices_per_tp // 2
                start_idx = center_idx - sampled_slices_per_tp // 2
                end_idx = start_idx + sampled_slices_per_tp

            # ensure indices are within bounds
            start_idx = max(0, start_idx)
            end_idx = min(end_idx, len(patient_folder.image_files))

            # sample slices
            for idx in range(start_idx, end_idx):
                # get previous and next samples if available
                previous_sample = PatientSample(directory=patient_folder.directory, image_path=patient_folder.image_files[idx - 1])
                next_sample = PatientSample(directory=patient_folder.directory, image_path=patient_folder.image_files[idx + 1])

                # create a sample for the current slice
                sample = PatientSample(
                    directory=patient_folder.directory,
                    image_path=patient_folder.image_files[idx],
                    previous_sample=previous_sample,
                    next_sample=next_sample
                )
                samples.append(sample)
    return samples


class BreastDCEMRI(Dataset[torch.Tensor]):
    """
    BC dataset class for loading and processing the BC dataset.

    This dataset contains DICOM images of breast dynamic contrast-enhanced MRI scans. The dataset need to be organized in a directory structure where each patient's images are stored in a subdirectory. For each patient, the images are sorted by slices and temporal points. For example, if a patient has 32 temporal points then each temporal point will have total_slices / 32 slices. If `num_slices_per_tp` is set to 10, then 10 slices in the center of each temporal point will be used. The dataset will load the images in pairs: one before and one after the target temporal point, and the target temporal point itself.

    - Properties:
        - root_dir: The root directory in `str` of the dataset.
        - samples: A list of `PatientSample` objects indicating patient index and local slice index.
        - transforms: The MONAI transforms to apply to the images.
    """
    samples: list[PatientSample]
    """List of tuples indicating patient index and local slice index."""
    transorms: Compose
    """The MONAI transforms to apply to the images."""

    def __init__(self, samples: list[PatientSample], batch_size: int, /, transforms: Compose | None = None, *, device: device = devices.CPU, drop_last: bool = False, num_workers: int | None = None, shuffle: bool = False) -> None:
        """
        Initialize the BreastDCEMRI dataset with a list of samples and optional transforms.

        - Parameters:
            - samples: A list of `PatientSample` objects.
            - transforms: Optional MONAI transforms to apply to the images.
            - device: The device to use for the dataset.
            - drop_last: Whether to drop the last incomplete batch.
            - num_workers: Number of workers for data loading.
            - shuffle: Whether to shuffle the dataset.
        """
        super().__init__(batch_size, device=device, drop_last=drop_last, num_workers=num_workers, shuffle=shuffle)
        self.samples = samples
        self.transforms = transforms if transforms is not None else self.load_transforms()

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Load the data at the given index in size of `C x H x W`.

        - Parameters:
            - index: The index of the data in `int`.
        - Returns: A `tuple` of input and output images in `torch.Tensor`.
        """
        # get sample according to new structure
        sample = self.samples[index]
        previous_sample, next_sample = sample.previous_sample, sample.next_sample
        assert previous_sample is not None and next_sample is not None, "Previous and next samples must be defined."

        # Helper to load a group of slices and concatenate along channels
        def load_group(paths: list[str]) -> torch.Tensor:
            imgs = [cast(torch.Tensor, self.transforms(p)) for p in paths]
            return torch.cat(imgs, dim=0)

        # Load image groups for prev/next/current
        input_1 = load_group(previous_sample.paths)
        input_2 = load_group(next_sample.paths)
        target = load_group(sample.paths)

        # Concatenate previous and next groups along channel dimension
        input_tensor = torch.cat((input_1, input_2), dim=0)
        target_tensor = target

        # Normalize the images to the range [-1, 1]
        input_tensor = input_tensor * 2 - 1
        target_tensor = target * 2 - 1
        return input_tensor, target_tensor

    @classmethod
    def from_directory(cls, root_dir: str, batch_size: int, /, meta_file: str, sampled_slices_per_tp: int | None = None, *args, group_size: int = 1, start_slice_idx: int | None = None, **kwargs) -> "BreastDCEMRI":
        """
        Create a BreastDCEMRI dataset from the dataset folder.

        - Parameters:
            - root_dir: The root directory of the dataset in `str`.
            - batch_size: The batch size for the dataset in `int`.
            - meta_file: The metadata file containing patient information in `str`.
            - sampled_slices_per_tp: The number of slices to sample per temporal point in `int`.
        - Returns: A `BreastDCEMRI` instance.
        """
        # get dataset folder
        dataset_folder = DatasetFolder.from_directory(root_dir, meta_file, group_size=group_size)
        return cls.from_folder(dataset_folder, batch_size, sampled_slices_per_tp=sampled_slices_per_tp, *args, start_slice_idx=start_slice_idx, **kwargs)

    @classmethod
    def from_folder(cls, folder: DatasetFolder, batch_size: int, /, sampled_slices_per_tp: int | None = None, *args, start_slice_idx: int | None = None, **kargs) -> "BreastDCEMRI":
        """
        Create a BreastDCEMRI dataset from the dataset folder.

        - Parameters:
            - folder: The dataset folder containing patient folders in `DatasetFolder`.
            - batch_size: The batch size for the dataset in `int`.
            - sampled_slices_per_tp: The number of slices to sample per temporal point in `int`.
        - Returns: A `BreastDCEMRI` instance.
        """
        # sample slices
        samples = folder.samples if sampled_slices_per_tp is None else sample_slices(folder, sampled_slices_per_tp, start_slice_idx=start_slice_idx)

        # filter the samples in `folder` so that all samples have both previous and next images
        samples = [s for s in samples if (s.previous_sample is not None and s.next_sample is not None)]
        return cls(samples, batch_size, *args, **kargs)

    @staticmethod
    def load_transforms() -> Compose:
        """
        Load MONAI transforms for reading DICOM images for the BC dataset.

        Returns: A MONAI Compose object with appropriate transformations.
        """
        return Compose([
            LoadImage(image_only=True, reader='PydicomReader'),
            EnsureChannelFirst(),
            Resize((256, 256)),
            ScaleIntensity(),
            ToTensor()
        ])

    @property
    def unbatched_len(self) -> int:
        # count total images
        return len(self.samples)
