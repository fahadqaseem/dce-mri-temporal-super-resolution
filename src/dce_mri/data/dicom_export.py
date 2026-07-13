import numpy as np
import pydicom.uid
import torch
from enum import Enum
from numpy.typing import NDArray
from pydicom import FileDataset, FileMetaDataset, Dataset


class ExportDataType(Enum):
    """Stored pixel precision for exported unsigned DICOM images."""
    B8 = 8
    B11 = 11
    B16 = 16

    @property
    def allocated_bits(self) -> int:
        """Return the DICOM storage width used for this precision."""
        return 8 if self.value <= 8 else 16

    def convert(self, x: NDArray) -> bytes:
        """
        Convert the input `NDArray` into `bytes` using current data type

        - Parameters:
            - x: The input `NDArray`
        - Returns: The `bytes` of the input `NDArray`
        """
        match self:
            case ExportDataType.B8:
                return x.astype(np.uint8).tobytes()
            case ExportDataType.B11:
                return x.astype(np.uint16).tobytes()
            case ExportDataType.B16:
                return x.astype(np.uint16).tobytes()


def export_dicom(img: NDArray | torch.Tensor, output_path: str, *, data_type: ExportDataType = ExportDataType.B8, orig_dicom: Dataset | None = None) -> Dataset:
    """
    Export an image to dicom format

    - Parameters:
        - img: An `np.NDArray` or `torch.Tensor` to save
        - output_path: The output path of the export dicom format in `str`
        - data_type: The `ExportDataType` to export
        - orig_dicom: The original dicom file in `Dataset` to copy from
    - Returns: A dicom `Dataset` that saved at `output_path`
    """
    # check img type, convert to numpy `NDArray` for pytorch tensors
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    # Convert normalized intensities without mutating the caller's array.
    max_stored_value = (2 ** data_type.value) - 1
    img = np.rint(np.clip(np.asarray(img), 0.0, 1.0) * max_stored_value)

    # convert to bytes
    img_in_bytes = data_type.convert(img)

    # initialize dicom
    rows, cols = int(img.shape[-2]), int(img.shape[-1])

    if orig_dicom is None:
        # initialize meta info
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
        file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
        file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = pydicom.uid.generate_uid()

        # initialize dicom
        rows, cols = int(img.shape[-2]), int(img.shape[-1])
        img_dicom = FileDataset(output_path, {}, file_meta=file_meta, preamble=b"\0" * 128)
        img_dicom.is_little_endian = True
        img_dicom.is_implicit_VR = False
        img_dicom.Rows = rows
        img_dicom.Columns = cols
        img_dicom.SamplesPerPixel = 1
        img_dicom.PhotometricInterpretation = "MONOCHROME2"
        img_dicom.PixelRepresentation = 0  # unsigned
        img_dicom.BitsAllocated = data_type.allocated_bits
        img_dicom.BitsStored = data_type.value
    else:
        img_dicom = orig_dicom.copy()
        img_dicom.Rows = rows
        img_dicom.Columns = cols

    # store pixel data
    img_dicom.PixelData = img_in_bytes  # [0, 256] UINT 8 bits, [0, 65546] UINT 16 bits
    img_dicom.BitsAllocated = data_type.allocated_bits
    img_dicom.BitsStored = data_type.value
    img_dicom.HighBit = data_type.value - 1

    # generate new UID
    img_dicom.SOPInstanceUID = pydicom.uid.generate_uid()
    img_dicom.SeriesInstanceUID = pydicom.uid.generate_uid()

    # other meta data
    img_dicom.SeriesDescription = "Predicted image"
    img_dicom.Modality = "MR"  # MRI

    # save to path
    img_dicom.save_as(output_path)
    return img_dicom


def _process_sample(task: tuple[str, str]) -> Dataset:
    """Worker function to normalize and export a single DICOM sample."""
    sample_path, export_path = task
    ds = pydicom.dcmread(sample_path, stop_before_pixels=False, specific_tags=None)
    image = np.asarray(ds.pixel_array, dtype=np.float32)

    # normalize intensities to [0, 1]
    min_val = image.min()
    max_val = image.max()
    range_val = max_val - min_val
    if range_val > 0:
        image -= min_val
        image /= range_val
    else:
        raise ValueError(f"Range is zero for image {sample_path}: {image.min()}, {image.max()}")

    return export_dicom(image, export_path)


if __name__ == "__main__":
    import os
    from argparse import ArgumentParser, Namespace
    from multiprocessing import Pool, cpu_count

    import numpy as np
    from tqdm import tqdm


    class ExportConfig(Namespace):
        dataset_dir: str
        export_dir: str
        meta_file: str

        def format(self) -> None:
            self.dataset_dir = os.path.normpath(self.dataset_dir)
            self.export_dir = os.path.normpath(self.export_dir)
            self.meta_file = os.path.normpath(self.meta_file)


    # get arguments
    parser = ArgumentParser("Convert to 8-bit DICOM images")
    parser.add_argument("dataset_dir", type=str, help="The dataset directory to convert.")
    parser.add_argument("export_dir", type=str, help="The export target directory.")
    parser.add_argument("-meta", "--meta_file", type=str, help="The meta file for the dataset.")
    args = parser.parse_args(namespace=ExportConfig())
    args.format()

    # list patient folders in the dataset directory
    patient_folders = [entry.path for entry in os.scandir(args.dataset_dir) if entry.is_dir()]

    # initialize export folder
    os.makedirs(args.export_dir, exist_ok=True)

    # prepare export jobs for multiprocessing
    export_jobs: list[tuple[str, str]] = []
    for patient_folder in patient_folders:
        # initialize export directory
        patient_id = os.path.basename(patient_folder)
        patient_export_dir = os.path.join(args.export_dir, patient_id)
        os.makedirs(patient_export_dir, exist_ok=True)

        # loop for each sample
        for sample in os.scandir(patient_folder):
            if sample.is_file():
                export_jobs.append((sample.path, os.path.join(patient_export_dir, sample.name)))

    # run export jobs
    if export_jobs:
        process_count = max(1, cpu_count() or 1)
        with Pool(processes=process_count) as pool:
            for _ in tqdm(pool.imap_unordered(_process_sample, export_jobs), total=len(export_jobs)):
                pass
            print("Done")
