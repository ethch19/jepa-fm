"""Preprocess the external CT cohorts and encode their clinical endpoints.

Per `--dataset`: pair every scan with its mask, run the shared `utils.process`
pipeline into <DS>/npy + <DS>/lesions.parquet, then encode the endpoints of the
raw clinical table into <DS>/labels/<task>.csv, plus one combined
<DS>/labels/all.csv (config/evals/tasks/*.yaml point there).
"""

from __future__ import annotations

import argparse
import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from jepa_fm.preprocessing.utils import (
    IMAGES_DIR,
    SEGMENTATIONS_DIR,
    Job,
    index_files,
    run,
)

DEFAULT_DATA_ROOT = Path("/mnt/ethch/data")
DATASETS = ("LCIO", "MainLC", "NSCLC-Radiogenomics", "MSK-ICI", "PD-1", "Rome")
ALL = "all"

TABLE_NAME = "lesions.parquet"
LABELS_DIR = "labels"
ALL_LABELS = "all.csv"
FILTERED_DIR = "_filtered"
SCAN_SUFFIX = ".nii.gz"
SEG_PREFIX = "seg"
ROME_SEGMENTATION = "segmentation.nii.gz"
ROME_MASK_STEM = ROME_SEGMENTATION.removesuffix(SCAN_SUFFIX)
MAX_MASK_LABEL = 64  # a label map, not an intensity volume
JOIN_COLUMN = "patient_id"
# utils.process calls the component index `label`; MSK-ICI ships a clinical
# `label` column and ingest.check_join refuses column names shared with meta
COMPONENT_COLUMN = "component"
# LCIO re-segments 33 of its 155 patients into `<seg><stem>_mc`; the `p`/`s` masks
# next to every patient are decoys and are never looked up
LCIO_MC_SUFFIX = "_mc"

SURVIVAL_CAP_DAYS = 1095.0
PDL1_THRESHOLD = 50.0
PDL1_FRACTION_LIMIT = 1.0
# `<1%` / `>99%` keep the number as written, the comparator is not a bound
PDL1_LEAD = re.compile(r"^[<>≥≤]?\s*(\d+(?:\.\d+)?)")
PDL1_SPREAD = re.compile(r"^[<>≥≤]?\s*(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)$")
LCIO_NOT_ASSESSABLE = ("NOT POSSIBLE", "INSUFFICIENT", "AWAITED")
DCB_MONTHS = 6.0
PD1_ID = "PD-1-Lung-{:05d}"
PD1_CRF_PREFIX = re.compile(r"PD-1-Lung-", re.IGNORECASE)
PD1_DIGITS = re.compile(r"(\d+)")
# the CRF decorates ids: `12*`, `12 (baseline)`; only a trailing annotation goes
ID_NOISE = re.compile(r"(?:\s*\*+|\s*\([^()]*\))+$")
MSK_DICOM_ID = re.compile(r"/mskmind_lung/(\d+)")

LCIO_IBOR = "iBOR"
LCIO_RESPONSE_3M = "3m Response"
LCIO_DCB = "DCB"
LCIO_PDL1 = "PD-L1 Raw"
LCIO_STUDY_ID = "Study ID"
LCIO_BALANCE = ["Gender", "PerformanceStatus", "Line", "Drug", "Age"]
MAINLC_CARE_ID = "care_id"
MAINLC_PDL1 = "PD-L1 % (total)"
MAINLC_SURVIVAL_TIME = "Survival Time (up to 3 years)"
MAINLC_DEAD = "Dead"
NSCLC_CASE_ID = "Case ID"
NSCLC_STATUS = "Survival Status"
NSCLC_DEATH_DAYS = "Time to Death (days)"
NSCLC_LAST_ALIVE = "Date of Last Known Alive"
NSCLC_CT_DATE = "CT Date"
MSK_IBOR_FILE = "mskcc_ibor.csv"
MSK_IBOR_PID = "pid"
MSK_IBOR = "ibor"
MSK_DICOM_PATH = "dicom_path"
MSK_PDL1 = "clinical_pdl1_score"
PD1_PATIENT_ID = "Patient ID"
PD1_RESPONSE = "Response.1"
ROME_STUDY_ID = "Study ID"
# the CRF header really carries a trailing space
ROME_IBOR = "Best Response (0 PD; 1 SD; 2 PR; 3 CR; 4 Not assessed)"
ROME_RESPONSE = "Duration of Response (months)"

IBOR_RESPONSE = frozenset({"icr", "ipr"})
IBOR_NO_RESPONSE = frozenset({"isd", "ipd", "iupd", "icpd"})

# clinical tables we cannot name from the repo alone; --clinical overrides them
CLINICAL_STEMS: dict[str, str] = {
    "LCIO": "LCIO_ANON_Oct26",
    "MainLC": "MainLC",
    "NSCLC-Radiogenomics": "NSCLC-Radiogenomics",
    "MSK-ICI": "MSK-ICI",
    "PD-1": "CRF-updated",
    "Rome": "IO-Data-CRF FPUCBM",
}
CLINICAL_SHEETS: dict[str, str] = {"Rome": "Data"}
CLINICAL_EXTENSIONS = (".csv", ".xlsx")
# metadata that is not a clinical table, and must not be picked up by the guess
NON_CLINICAL = frozenset({MSK_IBOR_FILE.removesuffix(".csv"), "label_indices"})
# xlsx -> csv once, so the task configs can point at plain csv files
XLSX_TABLES: dict[str, tuple[str, str]] = {
    "LCIO": ("LCIO_ANON_Oct26.csv", "Sheet1"),
    "PD-1": ("CRF-updated.csv", "Sheet1"),
    "Rome": ("IO-Data-CRF FPUCBM.csv", "Data"),
}

Pair = tuple[str, Path, Path]
Pairing = Callable[[Path, bool, bool], list[Pair]]
LabelBuilder = Callable[[Path, pd.DataFrame], pd.DataFrame]


# --- pure encoding helpers -------------------------------------------------


def as_patient_id(value: object) -> str:
    """Int ids (`190310`, `190310.0`) -> '190310'; text keeps its id, decoration dropped.

    The CRF annotates cells (`12*`, `12 (baseline)`) and pads them with spaces, so
    only the surrounding noise is removed; the id itself is never rewritten.
    """
    if isinstance(value, Integral):
        return str(int(value))
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return str(int(value)) if value.is_integer() else str(value)
    return ID_NOISE.sub("", str(value).strip()).strip()


def match_id(value: object) -> str:
    """Canonical key for matching ids: text, with zero padding dropped when numeric.

    A scan folder can pad an id that the CRF table stores as a number, so both
    sides of a match go through this; the emitted id keeps its own exact value.
    """
    text = as_patient_id(value)
    if not text.isdigit():
        return text
    return text.lstrip("0") or "0"


def pd1_patient_id(value: object) -> str:
    """`1_pre` / `1_pre_mask.nii.gz` / `PD-1-Lung-00001*` -> `PD-1-Lung-00001`.

    The CRF `Patient ID` column mixes bare scan numbers with annotated ids, so the
    digits are taken by regex after dropping the `PD-1-Lung-` prefix (which holds
    a `1` of its own).
    """
    stem = PD1_CRF_PREFIX.sub("", Path(str(value).strip()).name)
    for suffix in (SCAN_SUFFIX, ".nii"):
        stem = stem.removesuffix(suffix)
    match = PD1_DIGITS.search(stem)
    if match is None:
        raise ValueError(f"PD-1: no digits in the patient id {value!r}")
    return PD1_ID.format(int(match.group(1)))


def msk_dicom_patient_id(value: object) -> str | None:
    """Middle id of `/.../mskmind_lung/<id>/...`, the per-image patient key."""
    match = MSK_DICOM_ID.search(str(value))
    return match.group(1) if match else None


def patient_id(dataset: str, stem: str) -> str:
    """Cohort patient id for a scan stem; only PD-1 and MSK-ICI renumber."""
    if dataset == "PD-1":
        return pd1_patient_id(stem)
    if dataset == "MSK-ICI":
        return as_patient_id(stem)
    return stem.strip()


def mainlc_pdl1_percent(value: object) -> float | None:
    """`PD-L1 % (total)`: already a percentage, so `1` is 1 % and is not rescaled.

    The column carries a stray `%`, a comparator (`<1%`, `>99%`) or a note
    (`0(skin met)`), so the leading number wins; `10-20%` becomes its midpoint
    and an ambiguous `0/50%` drops.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    text = str(value).strip()
    if "/" in text:  # `0/50%`: two readings, neither defensible
        return None
    text = text.rstrip("%").strip()
    if (spread := PDL1_SPREAD.match(text)) is not None:
        return (float(spread.group(1)) + float(spread.group(2))) / 2.0
    number = PDL1_LEAD.match(text)
    return float(number.group(1)) if number is not None else None


def pdl1_label(percent: object) -> int | None:
    """TPS in percent -> 1 at >= 50 %; None when it does not parse."""
    try:
        value = float(percent)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return int(value >= PDL1_THRESHOLD)


def lcio_pdl1_label(value: object) -> int | None:
    """`PD-L1 Raw` mixes fractions, percents and prose: `0.8` -> 80 % -> 1.

    The CRF writes verdicts instead of numbers, so STRONG(LY) POSITIVE and a bare
    POSITIVE mean 100 %, WEAK(LY) POSITIVE means 10 % (not positive). A number
    <= 1 is a fraction (`1` -> 100 %); a not assessable cell (`?`, `AWAITED`,
    `INSUFFICIENT SAMPLE`) and an ambiguous `0/50%` drop.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    text = " ".join(str(value).split()).upper()
    if not text or text == "?" or any(word in text for word in LCIO_NOT_ASSESSABLE):
        return None
    if "STRONG" in text or ("POSITIVE" in text and "WEAK" not in text):
        return pdl1_label(100.0)
    if "WEAK" in text:
        return pdl1_label(10.0)
    if "/" in text:
        return None
    number = PDL1_LEAD.match(text)  # a trailing note (`10% right lung, neg left`)
    if number is None:
        return None
    percent = float(number.group(1))
    if percent <= PDL1_FRACTION_LIMIT:
        percent *= 100.0
    return pdl1_label(percent)


def binary_label(value: object) -> int | None:
    """Passthrough for a column that already holds 0/1 (MSK ibor, response, DCB)."""
    if value is None or value is pd.NA:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if number not in (0.0, 1.0):
        return None
    return int(number)


def lcio_ibor_label(value: object) -> int | None:
    """iCR/iPR -> 1, iSD/iPD/iUPD/iCPD -> 0, anything else dropped."""
    text = str(value).strip().lower()
    if text in IBOR_RESPONSE:
        return 1
    if text in IBOR_NO_RESPONSE:
        return 0
    return None


def rome_ibor_label(value: object) -> int | None:
    """CRF codes: 0 PD, 1 SD -> 0; 2 PR, 3 CR -> 1; 4 not assessed dropped."""
    try:
        code = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if code in (2.0, 3.0):
        return 1
    if code in (0.0, 1.0):
        return 0
    return None


def rome_dcb(value: object) -> int:
    """DCB = duration of response >= 6 months; a missing duration counts as no DCB."""
    try:
        months = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(months):
        return 0
    return int(months >= DCB_MONTHS)


def cap_survival(time_days: float, event: int) -> tuple[float, int]:
    """3-year horizon: anything beyond the cap is censored, not extrapolated."""
    if time_days > SURVIVAL_CAP_DAYS:
        return SURVIVAL_CAP_DAYS, 0
    return float(time_days), int(event)


# --- frame helpers ---------------------------------------------------------


def column(frame: pd.DataFrame, name: str) -> str:
    """The real column name, matched ignoring case and runs of whitespace."""

    def normalise(value: object) -> str:
        return " ".join(str(value).split()).lower()

    target = normalise(name)
    for candidate in frame.columns:
        if normalise(candidate) == target:
            return str(candidate)
    raise KeyError(f"no column {name!r} in the clinical table, it has {list(frame.columns)}")


def read_clinical(path: Path, sheet: str = "Sheet1") -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, sheet_name=sheet)
    return pd.read_csv(path, low_memory=False)


def binary_endpoint(name: str, values: pd.Series) -> pd.DataFrame:
    """0/1 endpoint frame with the rows that have no value dropped."""
    usable = values.dropna()
    return pd.DataFrame({name: usable.astype("int64")})


def survival_endpoint(time: pd.Series, event: pd.Series) -> pd.DataFrame:
    """Capped (time, event) frame; incomplete, negative and non 0/1 rows dropped."""
    frame = pd.DataFrame(
        {
            "os_time_days": pd.to_numeric(time, errors="coerce"),
            "os_event": pd.to_numeric(event, errors="coerce"),
        }
    ).dropna()
    frame = frame.loc[(frame["os_time_days"] > 0) & frame["os_event"].isin([0, 1])]
    capped = [
        cap_survival(days, int(flag))
        for days, flag in zip(frame["os_time_days"], frame["os_event"])
    ]
    return pd.DataFrame(
        {
            "os_time_days": pd.Series(
                [days for days, _ in capped], index=frame.index, dtype="float64"
            ),
            "os_event": pd.Series(
                [flag for _, flag in capped], index=frame.index, dtype="int64"
            ),
        }
    )


def finish(source: pd.DataFrame, key: str, endpoint: pd.DataFrame) -> pd.DataFrame:
    """Every source column plus the encoded endpoint, one row per patient_id."""
    ids = source[key].map(as_patient_id)
    drop = [name for name in (*endpoint.columns, JOIN_COLUMN) if name in source.columns]
    frame = source.drop(columns=drop).join(endpoint, how="inner")
    frame[JOIN_COLUMN] = ids.loc[frame.index]
    frame = frame.loc[frame[JOIN_COLUMN] != ""]
    if (duplicates := int(frame[JOIN_COLUMN].duplicated().sum())) > 0:
        logging.warning(f"{key}: {duplicates} duplicate patient row(s) dropped")
        frame = frame.loc[~frame[JOIN_COLUMN].duplicated()]
    return frame


# --- clinical tables -------------------------------------------------------


def export_csv(root: Path, name: str, sheet: str, overwrite: bool) -> Path:
    """xlsx -> csv once, so the task configs point at plain csv files."""
    target = root / name
    source = (root / name).with_suffix(".xlsx")
    if target.is_file() and not overwrite:
        return target
    if not source.is_file():
        logging.warning(f"{root.name}: no {source.name}, keeping {target.name}")
        return target
    read_clinical(source, sheet).to_csv(target, index=False)
    logging.info(f"{root.name}: {source.name}[{sheet}] -> {target.name}")
    return target


def clinical_path(root: Path, dataset: str, override: Path | None) -> Path:
    """The cohort's raw clinical table; guesses must be fixed with --clinical."""
    if override is not None:
        if not override.is_file():
            raise FileNotFoundError(f"{dataset}: --clinical {override} is not a file")
        return override
    stem = CLINICAL_STEMS[dataset]
    for extension in CLINICAL_EXTENSIONS:
        if (candidate := root / f"{stem}{extension}").is_file():
            return candidate
    candidates = sorted(
        path
        for directory in (root, root / "LABELS")
        if directory.is_dir()
        for path in directory.iterdir()
        if path.suffix.lower() in CLINICAL_EXTENSIONS and path.stem not in NON_CLINICAL
    )
    if len(candidates) == 1:
        logging.info(f"{dataset}: clinical table guessed as {candidates[0].name}")
        return candidates[0]
    raise FileNotFoundError(
        f"{dataset}: no clinical table at {root / stem}.* and "
        f"{len(candidates)} candidate(s) {[path.name for path in candidates]}; "
        f"pass --clinical {dataset}=<path>"
    )


# --- scan/mask pairing per cohort ------------------------------------------


def paired_scans(scan_root: Path, mask_root: Path) -> list[Pair]:
    """(stem, scan, mask) for every scan with a `<seg><stem>.nii.gz` mask."""
    scans = {
        path.name[: -len(SCAN_SUFFIX)]: path
        for path in index_files(scan_root, SCAN_SUFFIX)
    }
    pairs: list[Pair] = []
    skipped = 0
    for mask in index_files(mask_root, SCAN_SUFFIX):
        stem = mask.name[: -len(SCAN_SUFFIX)].removeprefix(SEG_PREFIX)
        scan = scans.pop(stem, None)
        if scan is None:
            skipped += 1
            continue
        pairs.append((stem, scan, mask))
    logging.info(
        f"{scan_root.name}: {skipped} mask(s) without a matching scan, "
        f"{len(scans)} scan(s) without a mask"
    )
    return sorted(pairs)


def lcio_pairs(root: Path, _write: bool = False, _overwrite: bool = False) -> list[Pair]:
    """`NIFTI/SEGMENTATIONS/FINAL/seg<stem>` next to `NIFTI/IMAGES/<stem>`.

    Only two exact mask names are ever looked up per stem: the plain clean mask,
    then the `_mc` one. The `seg<stem>p`/`seg<stem>s` re-segmentations cannot be
    selected by construction, not merely ranked last.
    """
    base = root / "NIFTI"
    masks = {
        path.name[: -len(SCAN_SUFFIX)]: path
        for path in index_files(base / "SEGMENTATIONS" / "FINAL", SCAN_SUFFIX)
    }
    pairs: list[Pair] = []
    fallback: list[str] = []
    for scan in index_files(base / "IMAGES", SCAN_SUFFIX):
        stem = scan.name[: -len(SCAN_SUFFIX)]
        mask = masks.get(f"{SEG_PREFIX}{stem}")
        if mask is None:
            mask = masks.get(f"{SEG_PREFIX}{stem}{LCIO_MC_SUFFIX}")
            if mask is None:
                logging.warning(f"LCIO: {stem} has no clean mask nor a _mc one")
                continue
            fallback.append(stem)
        pairs.append((stem, scan, mask))
    if fallback:
        logging.warning(
            f"LCIO: {len(fallback)} patient(s) fall back to {LCIO_MC_SUFFIX}: "
            f"{', '.join(fallback)}"
        )
    return pairs


def mainlc_pairs(root: Path, _write: bool = False, _overwrite: bool = False) -> list[Pair]:
    """`NIFTI_EC/SEGMENTATIONS/seg<pid>` next to `NIFTI_EC/IMAGES/<pid>`."""
    base = root / "NIFTI_EC"
    return paired_scans(base / "IMAGES", base / "SEGMENTATIONS")


def nsclc_pairs(root: Path, _write: bool = False, _overwrite: bool = False) -> list[Pair]:
    """One folder per case, holding `<case>.nii.gz` and `seg<case>_PET.nii.gz`."""
    base = root / "Nifti"
    pairs: list[Pair] = []
    for case in sorted(path for path in base.iterdir() if path.is_dir()):
        scan = case / f"{case.name}{SCAN_SUFFIX}"
        mask = case / f"{SEG_PREFIX}{case.name}_PET{SCAN_SUFFIX}"
        if scan.is_file() and mask.is_file():
            pairs.append((case.name, scan, mask))
        else:
            logging.warning(f"NSCLC-Radiogenomics: {case.name} lacks a scan or a PET mask")
    return pairs


def pd1_pairs(root: Path, _write: bool = False, _overwrite: bool = False) -> list[Pair]:
    """Only the pre-treatment scans; the `_post` folders are out of scope."""
    base = root / "IMAGES"
    pairs: list[Pair] = []
    for case in sorted(path for path in base.iterdir() if path.is_dir()):
        if not case.name.endswith("_pre"):
            continue
        scan = case / f"{case.name}{SCAN_SUFFIX}"
        mask = case / f"{case.name}_mask{SCAN_SUFFIX}"
        if scan.is_file() and mask.is_file():
            pairs.append((case.name, scan, mask))
        else:
            logging.warning(f"PD-1: {case.name} lacks a scan or a mask")
    return pairs


def rome_mask(masks: Sequence[Path], case: str) -> Path | None:
    """`Segmentation.nii.gz`/`segmentation_1.nii.gz`: any case, un-suffixed first."""
    if not masks:
        return None
    exact = [path for path in masks if path.name.lower() == ROME_SEGMENTATION]
    if exact:
        return exact[0]
    logging.warning(
        f"Rome: {case} has no {ROME_SEGMENTATION}, falling back to {masks[0].name}"
    )
    return masks[0]


def rome_pairs(root: Path, _write: bool = False, _overwrite: bool = False) -> list[Pair]:
    """One folder per case: one scan plus a `segmentation*.nii.gz` (case varies)."""
    base = root / "IMAGES"
    pairs: list[Pair] = []
    for case in sorted(path for path in base.iterdir() if path.is_dir()):
        files = sorted(path for path in case.iterdir() if path.name.endswith(SCAN_SUFFIX))
        masks = [path for path in files if path.name.lower().startswith(ROME_MASK_STEM)]
        mask = rome_mask(masks, case.name)
        scans = [path for path in files if path not in masks]
        if mask is None or len(scans) != 1:
            logging.warning(
                f"Rome: {case.name} holds {len(scans)} scan(s) and {len(masks)} mask(s)"
            )
            continue
        pairs.append((case.name, scans[0], mask))
    return pairs


def mask_labels(mask_path: Path) -> set[int]:
    """Distinct values of a label map, copied out of the image buffer."""
    # GetArrayViewFromImage would hand back a view into a buffer that dies with the
    # temporary image, so the array is copied instead
    mask = sitk.ReadImage(str(mask_path))
    return {int(value) for value in np.unique(sitk.GetArrayFromImage(mask))}


def filter_msk_mask(mask_path: Path, keep: int, target: Path) -> None:
    """Keep only the tumour the CRF asks for, on the original grid (no resampling)."""
    mask = sitk.ReadImage(str(mask_path))
    values = sitk.GetArrayFromImage(mask)
    binary = sitk.GetImageFromArray((values == keep).astype(np.uint8))
    binary.CopyInformation(mask)
    target.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(binary, str(target))


def msk_pairs(root: Path, write: bool = False, overwrite: bool = False) -> list[Pair]:
    """SEGMENTATIONS holds a labelled volume; keep the tumour label_indices.csv names."""
    labels = pd.read_csv(root / "LABELS" / "label_indices.csv", low_memory=False)
    keep = {
        match_id(identifier): int(index)
        for identifier, index in zip(labels["ID"], labels["Label_Index"])
    }
    pairs = [
        (stem, scan, mask)
        for stem, scan, mask in paired_scans(root / "IMAGES", root / "SEGMENTATIONS")
        if match_id(stem) in keep
    ]
    wanted = set(keep.values())
    if not pairs:
        raise RuntimeError(f"MSK-ICI: no scan matches label_indices.csv under {root}")

    targets: list[Pair] = []
    binary_only = True
    for stem, scan, mask in pairs:
        identifier = as_patient_id(stem)
        crf_index = keep[match_id(stem)]
        target = root / "npy" / FILTERED_DIR / f"{identifier}{SCAN_SUFFIX}"
        values = mask_labels(mask)
        if min(values) < 0 or max(values) > MAX_MASK_LABEL:
            raise RuntimeError(
                f"MSK-ICI: {mask.name} holds values {sorted(values)}, so it is not a "
                "label map; stopping instead of guessing"
            )
        if crf_index not in values:
            raise RuntimeError(
                f"MSK-ICI: {mask.name} does not hold the CRF label index {crf_index} "
                f"(values {sorted(values)}); the mask is not the CRF label map"
            )
        binary_only = binary_only and not (values - {0, 1})
        if write and (overwrite or not target.is_file()):
            filter_msk_mask(mask, crf_index, target)
        targets.append((stem, scan, target))

    if binary_only and len(wanted) > 1:
        raise RuntimeError(
            "MSK-ICI: the masks hold only value 1 while label_indices.csv declares "
            f"{sorted(wanted)}; the mask values are not the CRF indices, stopping"
        )
    return targets


PAIRINGS: dict[str, Pairing] = {
    "LCIO": lcio_pairs,
    "MainLC": mainlc_pairs,
    "NSCLC-Radiogenomics": nsclc_pairs,
    "MSK-ICI": msk_pairs,
    "PD-1": pd1_pairs,
    "Rome": rome_pairs,
}


def build_jobs(dataset: str, out: Path, pairs: Sequence[Pair]) -> list[Job]:
    """One Job per pair, with the npy layout the eval tasks read back."""
    jobs = []
    for stem, scan, mask in pairs:
        patient = patient_id(dataset, stem)
        jobs.append(
            Job(
                batch=dataset,
                patient_id=patient,
                stem=stem,
                scan_path=scan,
                mask_path=mask,
                img_path=out / IMAGES_DIR / patient / f"{stem}.npy",
                seg_path=out / SEGMENTATIONS_DIR / patient / f"{stem}_mask.npy",
            )
        )
    return jobs


# --- label builders, one per (cohort, task) --------------------------------


def lcio_ibor_binary(root: Path, source: pd.DataFrame) -> pd.DataFrame:
    values = source[column(source, LCIO_IBOR)].map(lcio_ibor_label)
    return finish(source, column(source, LCIO_STUDY_ID), binary_endpoint("ibor", values))


def lcio_response_3m(root: Path, source: pd.DataFrame) -> pd.DataFrame:
    values = source[column(source, LCIO_RESPONSE_3M)].map(binary_label)
    return finish(
        source, column(source, LCIO_STUDY_ID), binary_endpoint("response_3m", values)
    )


def lcio_dcb(root: Path, source: pd.DataFrame) -> pd.DataFrame:
    values = source[column(source, LCIO_DCB)].map(binary_label)
    return finish(source, column(source, LCIO_STUDY_ID), binary_endpoint("dcb", values))


def lcio_pdl1(root: Path, source: pd.DataFrame) -> pd.DataFrame:
    values = source[column(source, LCIO_PDL1)].map(lcio_pdl1_label)
    return finish(
        source, column(source, LCIO_STUDY_ID), binary_endpoint("pdl1_tps50", values)
    )


def mainlc_pdl1(root: Path, source: pd.DataFrame) -> pd.DataFrame:
    scores = source[column(source, MAINLC_PDL1)].map(mainlc_pdl1_percent)
    values = scores.map(pdl1_label)
    return finish(
        source, column(source, MAINLC_CARE_ID), binary_endpoint("pdl1_tps50", values)
    )


def mainlc_os_3y(root: Path, source: pd.DataFrame) -> pd.DataFrame:
    time = pd.to_numeric(source[column(source, MAINLC_SURVIVAL_TIME)], errors="coerce")
    event = pd.to_numeric(source[column(source, MAINLC_DEAD)], errors="coerce")
    return finish(
        source, column(source, MAINLC_CARE_ID), survival_endpoint(time, event)
    )


def nsclc_os_3y(root: Path, source: pd.DataFrame) -> pd.DataFrame:
    dead = source[column(source, NSCLC_STATUS)].astype(str).str.strip().str.lower()
    event = (dead == "dead").astype("int64")
    death_days = pd.to_numeric(source[column(source, NSCLC_DEATH_DAYS)], errors="coerce")
    alive_days = (
        pd.to_datetime(
            source[column(source, NSCLC_LAST_ALIVE)], errors="coerce", format="mixed"
        )
        - pd.to_datetime(
            source[column(source, NSCLC_CT_DATE)], errors="coerce", format="mixed"
        )
    ).dt.days
    time = pd.Series(np.where(event == 1, death_days, alive_days), index=source.index)
    return finish(source, column(source, NSCLC_CASE_ID), survival_endpoint(time, event))


def msk_ibor_binary(root: Path, _source: pd.DataFrame) -> pd.DataFrame:
    source = pd.read_csv(root / MSK_IBOR_FILE, low_memory=False)
    values = source[column(source, MSK_IBOR)].map(binary_label)
    return finish(source, column(source, MSK_IBOR_PID), binary_endpoint("ibor", values))


def msk_pdl1(root: Path, source: pd.DataFrame) -> pd.DataFrame:
    """One row per patient; the key is the middle id of `dicom_path`, not de_i_id."""
    scores = pd.to_numeric(source[column(source, MSK_PDL1)], errors="coerce")
    values = scores.map(pdl1_label)
    keys = source[column(source, MSK_DICOM_PATH)].map(msk_dicom_patient_id)
    frame = source.loc[keys.notna()].copy()
    frame[JOIN_COLUMN] = keys.loc[keys.notna()]
    return finish(frame, JOIN_COLUMN, binary_endpoint("pdl1_tps50", values.loc[keys.notna()]))


def pd1_response_3m(root: Path, source: pd.DataFrame) -> pd.DataFrame:
    """The CRF `Patient ID` is the scan number; images are keyed `PD-1-Lung-00001`."""
    values = source[column(source, PD1_RESPONSE)].map(binary_label)
    frame = source.copy()
    frame[JOIN_COLUMN] = frame[column(frame, PD1_PATIENT_ID)].map(pd1_patient_id)
    return finish(frame, JOIN_COLUMN, binary_endpoint("response_3m", values))


def rome_ibor_binary(root: Path, source: pd.DataFrame) -> pd.DataFrame:
    values = source[column(source, ROME_IBOR)].map(rome_ibor_label)
    return finish(source, column(source, ROME_STUDY_ID), binary_endpoint("ibor", values))


def rome_dcb_rule(root: Path, source: pd.DataFrame) -> pd.DataFrame:
    values = source[column(source, ROME_RESPONSE)].map(rome_dcb)
    return finish(source, column(source, ROME_STUDY_ID), binary_endpoint("dcb", values))


LABEL_BUILDERS: dict[tuple[str, str], LabelBuilder] = {
    ("LCIO", "ibor_binary"): lcio_ibor_binary,
    ("LCIO", "response_3m"): lcio_response_3m,
    ("LCIO", "dcb"): lcio_dcb,
    ("LCIO", "pdl1"): lcio_pdl1,
    ("MainLC", "pdl1"): mainlc_pdl1,
    ("MainLC", "os_3y"): mainlc_os_3y,
    ("NSCLC-Radiogenomics", "os_3y"): nsclc_os_3y,
    ("MSK-ICI", "ibor_binary"): msk_ibor_binary,
    ("MSK-ICI", "pdl1"): msk_pdl1,
    ("PD-1", "response_3m"): pd1_response_3m,
    ("Rome", "ibor_binary"): rome_ibor_binary,
    ("Rome", "dcb"): rome_dcb_rule,
}

ENDPOINT_COLUMNS: dict[str, tuple[str, ...]] = {
    "ibor_binary": ("ibor",),
    "response_3m": ("response_3m",),
    "dcb": ("dcb",),
    "pdl1": ("pdl1_tps50",),
    "os_3y": ("os_event", "os_time_days"),
}


# --- pipeline --------------------------------------------------------------


@dataclass(frozen=True)
class Options:
    data_root: Path
    datasets: tuple[str, ...]
    workers: int = 8
    overwrite: bool = False
    check: bool = False
    labels_only: bool = False
    clinical: tuple[tuple[str, Path], ...] = ()

    @property
    def write(self) -> bool:
        return not self.check


def finalise_table(
    table_path: Path,
    frame: pd.DataFrame | None,
    write: bool,
    previous: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """`label` -> `component`, so a clinical `label` column cannot break the join.

    A resumed `run` skips the pairs whose npy already exists and writes the table
    with the rows it processed alone, so `previous` is merged back on `node_id`.
    """
    if frame is None:
        if not table_path.is_file():
            return None
        return pd.read_parquet(table_path).rename(columns={"label": COMPONENT_COLUMN})

    frame = frame.rename(columns={"label": COMPONENT_COLUMN})
    if previous is not None:
        previous = previous.rename(columns={"label": COMPONENT_COLUMN})
        frame = pd.concat([previous, frame], ignore_index=True)
        frame = frame.drop_duplicates(subset="node_id", keep="last", ignore_index=True)
    if write:
        frame.to_parquet(table_path, index=False)
    return frame


def shared_conflict(
    name: str, task: str, merged: pd.DataFrame, frame: pd.DataFrame, shared: Sequence[str]
) -> None:
    """A clinical column two label files carry must agree where both have a value."""
    left = merged.set_index(JOIN_COLUMN)
    right = frame.set_index(JOIN_COLUMN)
    both = left.index.intersection(right.index)
    for label in shared:
        one = left.loc[both, label].astype("object")
        two = right.loc[both, label].astype("object")
        differs = one.notna() & two.notna() & (one != two)
        if bool(differs.any()):
            patient = both[differs.to_numpy()][0]
            raise ValueError(
                f"{name}: clinical column {label!r} disagrees for patient "
                f"{patient!r} between the combined labels and the {task} labels; "
                f"the two clinical sources do not match"
            )


def combined_labels(name: str, labels: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """One label table per dataset: outer merge of the endpoints on patient_id."""
    tasks = list(labels)
    merged = labels[tasks[0]].copy()
    for task in tasks[1:]:
        frame = labels[task]
        shared = sorted((set(merged.columns) & set(frame.columns)) - {JOIN_COLUMN})
        shared_conflict(name, task, merged, frame, shared)
        merged = merged.merge(
            frame, on=JOIN_COLUMN, how="outer", suffixes=("", f"_{task}")
        )
        for label in shared:  # the files agree where both have a value: fill holes
            copy = f"{label}_{task}"
            merged[label] = merged[label].where(merged[label].notna(), merged[copy])
            merged = merged.drop(columns=copy)
    return merged


def emit_labels(
    name: str,
    root: Path,
    labels: dict[str, pd.DataFrame],
    table: pd.DataFrame | None,
    source: pd.DataFrame,
    write: bool,
) -> None:
    for task, frame in labels.items():
        label, *_ = ENDPOINT_COLUMNS[task]
        if frame.empty:
            raise RuntimeError(
                f"{name}/{task}: no row survived the endpoint encoding out of "
                f"{len(source)} clinical row(s)"
            )
        detail = (
            f"{int(frame['os_event'].sum())} events"
            if task == "os_3y"
            else f"{int(frame[label].sum())} positive"
        )
        logging.info(
            f"{name}/{task}: {len(frame)} patients, {detail}, "
            f"dropped {len(source) - len(frame)} of {len(source)} clinical row(s)"
        )
        if table is not None:
            shared = sorted((set(table.columns) & set(frame.columns)) - {JOIN_COLUMN})
            if shared:
                raise ValueError(
                    f"{name}/{task}: column(s) {shared} are in both {TABLE_NAME} "
                    f"and the labels; rename one of them"
                )
            if not frame[JOIN_COLUMN].map(match_id).isin(table[JOIN_COLUMN].map(match_id)).any():
                raise RuntimeError(
                    f"{name}/{task}: none of the {len(frame)} {JOIN_COLUMN} values "
                    f"matches a patient in {TABLE_NAME}"
                )
        else:
            logging.warning(f"{name}/{task}: no {TABLE_NAME}, label columns not checked")
        if task != "os_3y" and frame[label].nunique() < 2:  # survival can hold one event
            raise RuntimeError(
                f"{name}/{task}: the endpoint column parsed to the single class "
                f"{sorted(set(frame[label]))}, so it is not encoded correctly"
            )
        if write:
            path = root / LABELS_DIR / f"{task}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False)
    combined = combined_labels(name, labels)
    logging.info(
        f"{name}/all: {len(combined)} patients, {len(combined.columns)} columns "
        f"from {len(labels)} endpoint(s)"
    )
    if write:
        path = root / LABELS_DIR / ALL_LABELS
        path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(path, index=False)


def prepare_cohort(name: str, options: Options) -> None:
    root = options.data_root / name
    if not root.is_dir():
        logging.warning(f"{name}: no directory at {root}, skipping")
        return
    out = root / "npy"
    table_path = root / TABLE_NAME
    overrides = dict(options.clinical)

    if options.write and name in XLSX_TABLES:
        export_csv(root, *XLSX_TABLES[name], overwrite=options.overwrite)

    table = None
    previous = None
    if not options.labels_only:
        jobs = build_jobs(name, out, PAIRINGS[name](root, options.write, options.overwrite))
        logging.info(f"{name}: {len(jobs)} scan+mask pairs -> {out}")
        if options.write:
            # run skips the pairs whose npy exists, so its frame is partial on resume
            if table_path.is_file() and not options.overwrite:
                previous = pd.read_parquet(table_path)
            table = run(jobs, out, table_path, options.workers, options.overwrite)
    table = finalise_table(table_path, table, options.write, previous)

    try:
        source_path = clinical_path(root, name, overrides.get(name))
        source = read_clinical(source_path, CLINICAL_SHEETS.get(name, "Sheet1"))
    except FileNotFoundError as error:
        if not options.check:
            raise
        logging.error(str(error))
        return
    logging.info(f"{name}: {len(source)} clinical rows from {source_path.name}")
    labels = {
        task: build(root, source)
        for (dataset, task), build in LABEL_BUILDERS.items()
        if dataset == name
    }
    emit_labels(name, root, labels, table, source, options.write)


def resolve_datasets(names: Sequence[str] | None) -> tuple[str, ...]:
    if not names or ALL in names:
        return DATASETS
    return tuple(name for name in DATASETS if name in set(names))


def parse_overrides(entries: Sequence[str]) -> tuple[tuple[str, Path], ...]:
    overrides = {}
    for entry in entries:
        dataset, _, path = entry.partition("=")
        if dataset not in DATASETS or not path:
            raise SystemExit(
                f"--clinical wants DATASET=PATH with DATASET one of {list(DATASETS)}, "
                f"got {entry!r}"
            )
        overrides[dataset] = Path(path)
    return tuple(overrides.items())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--dataset",
        action="append",
        choices=[*DATASETS, ALL],
        default=None,
        help="cohort to prepare, repeatable (default: all)",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check", action="store_true", help="report only, write nothing")
    parser.add_argument(
        "--labels-only", action="store_true", help="skip the npy preprocessing"
    )
    parser.add_argument(
        "--clinical",
        action="append",
        default=[],
        metavar="DATASET=PATH",
        help="override a clinical table the defaults cannot find",
    )
    return parser.parse_args()


def main() -> None:
    """Preprocess each cohort, then write its component table and label csvs."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    options = Options(
        data_root=args.data_root,
        datasets=resolve_datasets(args.dataset),
        workers=args.workers,
        overwrite=args.overwrite,
        check=args.check,
        labels_only=args.labels_only,
        clinical=parse_overrides(args.clinical),
    )
    logging.info(
        f"datasets={list(options.datasets)}, workers={options.workers}, "
        f"check={options.check}, labels_only={options.labels_only}"
    )
    for name in options.datasets:
        prepare_cohort(name, options)


if __name__ == "__main__":
    main()
