import gzip
import io
import zipfile

from app.preprocessing.validation import validate_dicom_zip, validate_nifti
from tests.conftest import nifti_bytes


def _dicom_bytes() -> bytes:
    return b"\x00" * 128 + b"DICM" + b"\x00" * 64


def test_validate_nifti_unit_and_corrupt_gzip(tmp_path):
    ok = tmp_path / "ok.nii"
    ok.write_bytes(nifti_bytes((10, 11, 12), (2.0, 2.0, 3.0)))
    res = validate_nifti(ok, gz=False)
    assert res.ok
    assert res.info["shape"] == [10, 11, 12]
    assert res.info["voxel_spacing_mm"] == [2.0, 2.0, 3.0]

    trunc = tmp_path / "trunc.nii.gz"
    trunc.write_bytes(gzip.compress(nifti_bytes())[:20])
    assert not validate_nifti(trunc, gz=True).ok


def test_dicom_zip_ignores_macosx_and_enforces_limits(tmp_path):
    zp = tmp_path / "mac.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("__MACOSX/._1.dcm", b"appledouble")
        z.writestr(".DS_Store", b"finder")
        z.writestr("series/1.dcm", _dicom_bytes())
        z.writestr("series/2.dcm", _dicom_bytes())
    zp.write_bytes(buf.getvalue())

    res = validate_dicom_zip(zp)
    assert res.ok
    assert res.info["dicom_file_count"] == 2

    too_many = validate_dicom_zip(zp, max_entries=1)
    assert not too_many.ok and "too many" in too_many.message.lower()

    too_big = validate_dicom_zip(zp, max_uncompressed=10)
    assert not too_big.ok and "too large" in too_big.message.lower()
