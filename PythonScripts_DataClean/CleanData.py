import csv
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

baseDir = Path(__file__).resolve().parent
geometryFile = baseDir / "CFD_Geometry.xlsx"
cfdDataDir = baseDir / "CFD_Data"

# Choose target variable: "Pressure Drop [Pa]" or "Max. Velocity [m/s]"
targetCol = "Pressure Drop [Pa]"
targetOutputName = "pressure_drop_pa"

materials = ["Air", "CO2", "Nitrogen", "Propane"]
geometryCols = [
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
inputHeaders = (
    geometryCols
    + ["flow_outlet_2_velocity_ms", "flow_inlet_1_pressure_pa"]
    + [f"material_{m}" for m in materials]
)

randomSeed = 42

# Step 1: Load geometry table from CFD_Geometry.xlsx
ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
with zipfile.ZipFile(geometryFile) as zf:
    sharedStrings = []
    if "xl/sharedStrings.xml" in zf.namelist():
        ssRoot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        for si in ssRoot.findall(f"{ns}si"):
            sharedStrings.append("".join(t.text or "" for t in si.iter(f"{ns}t")))

    sheetRoot = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
    rawRows = []
    for rowEl in sheetRoot.iter(f"{ns}row"):
        rowMap = {}
        for cellEl in rowEl.iter(f"{ns}c"):
            ref = cellEl.attrib.get("r", "")
            valEl = cellEl.find(f"{ns}v")
            if valEl is None or valEl.text is None:
                continue

            colIdx = 0
            for ch in ref:
                if ch.isalpha():
                    colIdx = colIdx * 26 + (ord(ch.upper()) - ord("A") + 1)

            val = valEl.text
            if cellEl.attrib.get("t") == "s":
                val = sharedStrings[int(val)]
            rowMap[colIdx - 1] = val
        if rowMap:
            rawRows.append(rowMap)

headers = {idx: name.strip() for idx, name in rawRows[0].items()}
geometryBySample = {}
for rowMap in rawRows[1:]:
    record = {headers[idx]: val for idx, val in rowMap.items() if idx in headers}
    if "Sample" not in record:
        continue
    sampleId = int(float(record["Sample"]))
    geometryBySample[sampleId] = {col: float(record[col]) for col in geometryCols}

# Step 2: Load and filter solved CFD runs from CFD_Data/*.csv
csvFiles = sorted(cfdDataDir.glob("*.csv"))
dataset = []

for csvPath in csvFiles:
    match = re.search(r"sample(\d+)", csvPath.name, re.IGNORECASE)
    if not match:
        raise ValueError(f"Could not parse sample number from {csvPath.name}")

    sampleId = int(match.group(1))
    geom = geometryBySample[sampleId]
    geomFeatures = [geom[col] for col in geometryCols]

    with csvPath.open("r", newline="", encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            if row.get("Up to date", "").strip() != "Solved":
                continue

            # Step 3: One-hot encode material and build feature/target rows
            material = row["Material 1"].strip()
            if material not in materials:
                raise ValueError(f"Unexpected material {material!r} in {csvPath.name}")

            velocity = float(row["Flow Outlet 2, Velocity [m/s]"])
            pressure = float(row["Flow Inlet 1, Pressure [Pa]"])
            target = float(row[targetCol])

            matOneHot = [1.0 if material == m else 0.0 for m in materials]
            features = geomFeatures + [velocity, pressure] + matOneHot
            dataset.append((features, target))

# Step 4: Shuffle rows
random.Random(randomSeed).shuffle(dataset)

# Step 5: Write trainInput.csv and trainTarget.csv
with (baseDir / "trainInput.csv").open("w", newline="", encoding="utf-8") as fIn:
    writer = csv.writer(fIn, lineterminator="\n")
    writer.writerow(inputHeaders)
    for features, _ in dataset:
        writer.writerow(features)

with (baseDir / "trainTarget.csv").open("w", newline="", encoding="utf-8") as fTgt:
    writer = csv.writer(fTgt, lineterminator="\n")
    writer.writerow([targetOutputName])
    for _, target in dataset:
        writer.writerow([target])

print(
    f"Cleaned {len(dataset)} CFD rows ({len(inputHeaders)} features -> {targetCol}) "
    f"into trainInput.csv and trainTarget.csv"
)
