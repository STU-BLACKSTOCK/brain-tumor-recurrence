"""Lightweight, dependency-free upload validation (no nibabel/pydicom needed at this stage).

Checks file signatures and basic NIfTI-1 header fields. Deep validation (orientation, spacing
sanity, mask alignment) belongs in the ML preprocessing stage (see ML_IMPLEMENTATION_GUIDE.md).
"""
import gzip
import math
import struct
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from app.schemas.enums import FileFormat

MAX_ZIP_ENTRIES = 20000
MAX_ZIP_UNCOMPRESSED_BYTES = 16 * 1024**3


@dataclass
class ValidationResult:
    ok: bool
    message: str
    info: dict[str, Any] = field(default_factory=dict)


def detect_format(filename: str) -> FileFormat | None:
    n = filename.lower()
    if n.endswith(".nii.gz"):
        return FileFormat.NIFTI_GZ
    if n.endswith(".nii"):
        return FileFormat.NIFTI
    if n.endswith(".zip"):
        return FileFormat.DICOM_ZIP
    return None


def _parse_nifti1_header(h: bytes) -> ValidationResult:
    if len(h) < 348:
        return ValidationResult(False, "File too small to contain a NIfTI-1 header.")
    for endian in ("<", ">"):
        if struct.unpack(endian + "i", h[:4])[0] == 348:
            break
    else:
        if struct.unpack("<i", h[:4])[0] == 540 or struct.unpack(">i", h[:4])[0] == 540:
            return ValidationResult(False, "NIfTI-2 files are not supported yet; please convert to NIfTI-1.")
        return ValidationResult(False, "Invalid NIfTI header (unexpected header size).")
    magic = h[344:348]
    if magic not in (b"n+1\x00", b"ni1\x00"):
        return ValidationResult(False, "Invalid NIfTI magic string.")
    dim = struct.unpack(endian + "8h", h[40:56])
    pixdim = struct.unpack(endian + "8f", h[76:108])
    ndim = dim[0]
    if not 3 <= ndim <= 4 or any(d < 1 for d in dim[1:ndim + 1]):
        return ValidationResult(False, f"Expected a 3D (or 4D) volume, header reports {ndim} dimensions.")
    warnings = []
    if ndim == 4 and dim[4] > 1:
        warnings.append("4D volume: only a single 3D volume per modality/timepoint is expected.")
    spacing = [float(p) for p in pixdim[1:4]]
    if any((not math.isfinite(s)) or s <= 0 for s in spacing):
        warnings.append("Non-positive or invalid voxel spacing in header.")
    safe_spacing = [round(s, 4) if math.isfinite(s) else 0.0 for s in spacing]
    return ValidationResult(True, "Valid NIfTI-1 header.", {
        "shape": list(dim[1:ndim + 1]), "voxel_spacing_mm": safe_spacing, "ndim": ndim, "warnings": warnings})


def validate_nifti(path: Path, gz: bool) -> ValidationResult:
    try:
        if gz:
            with open(path, "rb") as raw:
                if raw.read(2) != b"\x1f\x8b":
                    return ValidationResult(False, "File is not a readable .nii.gz (gzip) archive.")
            with gzip.open(path, "rb") as f:
                head = f.read(348)
        else:
            with open(path, "rb") as f:
                head = f.read(348)
    except (OSError, EOFError, gzip.BadGzipFile, zlib.error):
        return ValidationResult(False, "File is not a readable " + (".nii.gz (gzip) archive." if gz else ".nii file."))
    return _parse_nifti1_header(head)


def validate_dicom_zip(path: Path, max_entries: int = MAX_ZIP_ENTRIES,
                       max_uncompressed: int = MAX_ZIP_UNCOMPRESSED_BYTES) -> ValidationResult:
    """A DICOM series must be uploaded as a .zip containing .dcm files (browsers can't send folders reliably)."""
    try:
        with zipfile.ZipFile(path) as z:
            infos = []
            for info in z.infolist():
                norm = info.filename.replace("\\", "/")
                parts = norm.split("/")
                if info.is_dir() or "__MACOSX" in parts or parts[-1].startswith("."):
                    continue
                if norm.startswith("/") or ".." in parts:
                    return ValidationResult(False, "Archive contains unsafe file paths.")
                if info.flag_bits & 0x1:
                    return ValidationResult(False, "Encrypted archives are not supported.")
                infos.append(info)

            if len(infos) > max_entries:
                return ValidationResult(False, "Archive contains too many files.")
            if sum(i.file_size for i in infos) > max_uncompressed:
                return ValidationResult(False, "Archive is too large when extracted.")

            dicoms = [i for i in infos if i.filename.lower().endswith(".dcm") or "." not in Path(i.filename).name]
            if not dicoms:
                return ValidationResult(False, "No DICOM (.dcm) files found in the archive.")

            # Sample up to 20 DICOM candidates (prioritizing explicit .dcm files) for the DICM preamble.
            sampled = sorted(dicoms, key=lambda i: not i.filename.lower().endswith(".dcm"))[:20]
            hits = 0
            for info in sampled:
                with z.open(info) as f:
                    pre = f.read(132)
                if len(pre) >= 132 and pre[128:132] == b"DICM":
                    hits += 1
                elif info.filename.lower().endswith(".dcm"):
                    return ValidationResult(False, "Files in the archive do not look like DICOM (missing DICM preamble).")
            if hits == 0:
                return ValidationResult(False, "Files in the archive do not look like DICOM (missing DICM preamble).")
    except (zipfile.BadZipFile, OSError, zlib.error, RuntimeError):
        return ValidationResult(False, "File is not a valid .zip archive.")
    return ValidationResult(True, "DICOM archive looks valid.", {"dicom_file_count": len(dicoms), "warnings": []})


def convert_dicom_zip_to_nifti(zip_path: Path, out_nii_gz: Path) -> Optional[ValidationResult]:
    """Extract safe DICOM entries and attempt SimpleITK 3D series -> NIfTI conversion.

    Returns a valid NIfTI ValidationResult if conversion succeeded, or None if the zip does not
    hold a readable 3D DICOM pixel series (allowing safe fallback to stored DICOM archive).
    """
    import shutil
    import tempfile

    import SimpleITK as sitk

    tmp_dir = Path(tempfile.mkdtemp(prefix="dcm_conv_"))
    try:
        with zipfile.ZipFile(zip_path) as z:
            for idx, info in enumerate(z.infolist()):
                norm = info.filename.replace("\\", "/")
                parts = norm.split("/")
                if info.is_dir() or "__MACOSX" in parts or parts[-1].startswith(".") or norm.startswith("/") or ".." in parts:
                    continue
                target = tmp_dir / f"{idx:05d}_{Path(norm).name}"
                with z.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)

        series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(tmp_dir))
        if not series_ids:
            return None
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tmp_dir), series_ids[0])
        if not files:
            return None
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(files)
        img = reader.Execute()
        if img.GetDimension() < 3 or any(s <= 0 for s in img.GetSize()[:3]):
            return None
        out_nii_gz.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(img, str(out_nii_gz))
        res = validate_nifti(out_nii_gz, gz=True)
        if not res.ok:
            out_nii_gz.unlink(missing_ok=True)
            return None
        info = dict(res.info)
        info["warnings"] = list(info.get("warnings", [])) + ["Converted DICOM series automatically to NIfTI (.nii.gz)."]
        return ValidationResult(True, "DICOM series converted to NIfTI (.nii.gz).", info)
    except Exception:
        out_nii_gz.unlink(missing_ok=True)
        return None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
