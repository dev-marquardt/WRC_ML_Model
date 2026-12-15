import csv
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

# Configuration
BASE_DIR = Path(__file__).resolve().parent
GEOMETRY_XLSX = BASE_DIR / "CFD_Geometry.xlsx"
CFD_DATA_DIR = BASE_DIR / "CFD_Data"

# Choose target variable: "Pressure Drop [Pa]" or "Max. Velocity [m/s]"
TARGET_COL = "Pressure Drop [Pa]"
TARGET_OUTPUT_NAME = "pressure_drop_pa"

MATERIALS = ["Air", "CO2", "Nitrogen", "Propane"]
GEOMETRY_COLS = [
    "Annulus_Sector_Inner_Radius",
    "Annulus_Sector_Outer_Radius",
    "Transition_Length",
    "Connection_Length",
    "Approach_Angle",
    "Wall_Thickness",
    "Transition_Smoothness_1",
    "Transition_Smoothness_2",
    "Annulus_Sector_Radii_Angle_Rad",
]

# Header names must not contain commas because RawDataInput.c counts commas on line 1.
INPUT_HEADERS = (
    GEOMETRY_COLS
    + ["flow_outlet_2_velocity_ms", "flow_inlet_1_pressure_pa"]
    + [f"material_{m}" for m in MATERIALS]
)

RANDOM_SEED = 42


def _col_index_from_ref(cell_ref: str) -> int:
    col_letters = "".join(ch for ch in cell_ref if ch.isalpha())
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def load_geometry_xlsx(xlsx_path: Path) -> dict[int, dict[str, float]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(xlsx_path) as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f"{ns}si"):
                text = "".join(t.text or "" for t in si.iter(f"{ns}t"))
                shared_strings.append(text)

        sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows_raw: list[dict[int, str]] = []
        for row_el in sheet_root.iter(f"{ns}row"):
            row_map: dict[int, str] = {}
            for cell_el in row_el.iter(f"{ns}c"):
                ref = cell_el.attrib.get("r", "")
                cell_type = cell_el.attrib.get("t")
                val_el = cell_el.find(f"{ns}v")
                if val_el is None or val_el.text is None:
                    continue
                val = val_el.text
                if cell_type == "s":
                    val = shared_strings[int(val)]
                row_map[_col_index_from_ref(ref)] = val
            if row_map:
                rows_raw.append(row_map)

    if not rows_raw:
        raise ValueError(f"No rows found in {xlsx_path}")

    header_row = rows_raw[0]
    headers = {idx: name.strip() for idx, name in header_row.items()}

    geometry_by_sample: dict[int, dict[str, float]] = {}
    for row_map in rows_raw[1:]:
        record = {headers[idx]: val for idx, val in row_map.items() if idx in headers}
        if "Sample" not in record:
            continue
        sample_id = int(float(record["Sample"]))
        geometry_by_sample[sample_id] = {
            col: float(record[col]) for col in GEOMETRY_COLS
        }
    return geometry_by_sample


def load_cfd_rows(geometry_by_sample: dict[int, dict[str, float]]) -> list[tuple[list[float], float]]:
    csv_files = sorted(CFD_DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {CFD_DATA_DIR}")

    dataset: list[tuple[list[float], float]] = []
    for csv_path in csv_files:
        match = re.search(r"sample(\d+)", csv_path.name, re.IGNORECASE)
        if not match:
            raise ValueError(f"Could not parse sample number from {csv_path.name}")
        sample_id = int(match.group(1))
        if sample_id not in geometry_by_sample:
            raise KeyError(f"Sample {sample_id} from {csv_path.name} not found in {GEOMETRY_XLSX.name}")

        geom = geometry_by_sample[sample_id]
        geom_features = [geom[col] for col in GEOMETRY_COLS]

        with csv_path.open("r", newline="", encoding="utf-8-sig") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                if row.get("Up to date", "").strip() != "Solved":
                    continue

                material = row["Material 1"].strip()
                if material not in MATERIALS:
                    raise ValueError(f"Unexpected material {material!r} in {csv_path.name}")

                velocity = float(row["Flow Outlet 2, Velocity [m/s]"])
                pressure = float(row["Flow Inlet 1, Pressure [Pa]"])
                target = float(row[TARGET_COL])

                mat_one_hot = [1.0 if material == m else 0.0 for m in MATERIALS]
                features = geom_features + [velocity, pressure] + mat_one_hot
                dataset.append((features, target))

    return dataset


def write_split(
    input_path: Path,
    target_path: Path,
    rows: list[tuple[list[float], float]],
) -> None:
    with input_path.open("w", newline="", encoding="utf-8") as f_in:
        writer = csv.writer(f_in, lineterminator="\n")
        writer.writerow(INPUT_HEADERS)
        for features, _ in rows:
            writer.writerow(features)

    with target_path.open("w", newline="", encoding="utf-8") as f_tgt:
        writer = csv.writer(f_tgt, lineterminator="\n")
        writer.writerow([TARGET_OUTPUT_NAME])
        for _, target in rows:
            writer.writerow([target])


def main() -> None:
    geometry_by_sample = load_geometry_xlsx(GEOMETRY_XLSX)
    rows = load_cfd_rows(geometry_by_sample)

    random.Random(RANDOM_SEED).shuffle(rows)

    write_split(BASE_DIR / "trainInput.csv", BASE_DIR / "trainTarget.csv", rows)

    print(
        f"Cleaned {len(rows)} CFD rows ({len(INPUT_HEADERS)} features -> {TARGET_COL}) "
        f"into trainInput.csv and trainTarget.csv"
    )


if __name__ == "__main__":
    main()
