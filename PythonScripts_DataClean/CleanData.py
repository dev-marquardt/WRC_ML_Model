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

# Material properties: [Density (kg/m^3), Viscosity (Pa*s)]
materials = {
    "Air": [1.16, 1.832e-5],
    "CO2": [1.8393, 1.4675e-5],
    "Nitrogen": [1.1648, 1.7573e-5],
    "Propane": [1.865, 7.9877e-6],
}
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
    + ["material_density_kg_m3", "material_viscosity_pa_s"]
)

randomSeed = 42

# Step 1: Load Train and Test geometry tables from CFD_Geometry.xlsx
ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
with zipfile.ZipFile(geometryFile) as zf:
    sharedStrings = []
    if "xl/sharedStrings.xml" in zf.namelist():
        ssRoot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        for si in ssRoot.findall(f"{ns}si"):
            sharedStrings.append("".join(t.text or "" for t in si.iter(f"{ns}t")))

    def readSheet(sheetPath, idCol):
        sheetRoot = ET.fromstring(zf.read(sheetPath))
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
        geomMap = {}
        for rowMap in rawRows[1:]:
            record = {headers[idx]: val for idx, val in rowMap.items() if idx in headers}
            if idCol not in record:
                continue
            geomId = int(float(record[idCol]))
            geomMap[geomId] = {col: float(record[col]) for col in geometryCols}
        return geomMap

    trainGeom = readSheet("xl/worksheets/sheet1.xml", "Sample")
    testGeom = readSheet("xl/worksheets/sheet2.xml", "test")

# Step 2: Load and filter solved CFD runs from CFD_Data/*.csv
csvFiles = sorted(cfdDataDir.glob("*.csv"))
trainDataset = []
testDataset = []

for csvPath in csvFiles:
    sampleMatch = re.search(r"sample(\d+)", csvPath.name, re.IGNORECASE)
    testMatch = re.search(r"test(\d+)", csvPath.name, re.IGNORECASE)

    if sampleMatch:
        geom = trainGeom[int(sampleMatch.group(1))]
        targetList = trainDataset
    elif testMatch:
        geom = testGeom[int(testMatch.group(1))]
        targetList = testDataset
    else:
        raise ValueError(f"Could not parse sample or test number from {csvPath.name}")

    geomFeatures = [geom[col] for col in geometryCols]

    with csvPath.open("r", newline="", encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            if row.get("Up to date", "").strip() != "Solved":
                continue

            # Step 3: Map material to density/viscosity and build feature/target rows
            material = row["Material 1"].strip()
            if material not in materials:
                raise ValueError(f"Unexpected material {material!r} in {csvPath.name}")

            velocity = float(row["Flow Outlet 2, Velocity [m/s]"])
            pressure = float(row["Flow Inlet 1, Pressure [Pa]"])
            target = float(row[targetCol])

            matParams = materials[material]
            features = geomFeatures + [velocity, pressure] + matParams
            targetList.append((features, target))

# Step 4: Shuffle rows
random.Random(randomSeed).shuffle(trainDataset)
random.Random(randomSeed).shuffle(testDataset)

# Step 5: Write train and test CSVs
for prefix, rows in [("train", trainDataset), ("test", testDataset)]:
    with (baseDir / f"{prefix}Input.csv").open("w", newline="", encoding="utf-8") as fIn:
        writer = csv.writer(fIn, lineterminator="\n")
        writer.writerow(inputHeaders)
        for features, _ in rows:
            writer.writerow(features)

    with (baseDir / f"{prefix}Target.csv").open("w", newline="", encoding="utf-8") as fTgt:
        writer = csv.writer(fTgt, lineterminator="\n")
        writer.writerow([targetOutputName])
        for _, target in rows:
            writer.writerow([target])

print(
    f"Cleaned {len(trainDataset)} train rows and {len(testDataset)} test rows "
    f"({len(inputHeaders)} features -> {targetCol})"
)
