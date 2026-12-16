# WRC ML Model (`CFD_ML`)

A lightweight neural network written in C for training, benchmarking, saving/loading, and running predictions on tabular CFD data, paired with Python scripts for data preparation and an optional GUI.

---

## Project Structure

- `main.c` — Interactive CLI entry point for loading, training, benchmarking, saving, and predicting.
- `ModelNFL.c` / `ModelNFL.h` — Neural network layer creation, training, prediction, and benchmarking.
- `RawDataInput.c` / `RawDataInput.h` — CSV dataset loading and normalization utilities.
- `Model_IO.c` / `Model_IO.h` — Binary model serialization (save/load).
- `mathFunctions.c` / `mathFunctions.h` — Core math helpers.
- `PythonScripts_DataClean/` — Data cleaning script (`CleanData.py`) and generated training CSVs (`trainInput.csv`, `trainTarget.csv`). The geometry data (`CFD_Geometry.xlsx`) is exported from the Fusion 360 parametric model.
- `gui.py` — Optional Python GUI wrapper.
- `CMakeLists.txt` — CMake build configuration (C11).

---

## Prerequisites

- **C11 compiler & CMake** (e.g., CLion, GCC, Clang, or MSVC)
- **Python 3** (for running data cleaning and the optional GUI)

---

## Quick Start

### Option A: Using CLion
If you have CLion installed, open the project folder, let CMake load automatically, and click **Run**.

### Option B: Without CLion (Simple Terminal Setup)
If you don't use CLion, you only need **Python** and a **C compiler + CMake** installed on your computer:
1. **Install Python:** Download and install Python 3 from [python.org](https://www.python.org/downloads/).
2. **Install CMake & a C Compiler:**
   - **Windows:** Install [CMake](https://cmake.org/download/) and [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (select "Desktop development with C++").
   - **Mac:** Open Terminal and run `xcode-select --install`, then install CMake (`brew install cmake`).
   - **Linux:** Run `sudo apt install build-essential cmake`.
3. **Open a terminal** in the project folder and run these two commands:
   - **Build the program:**
     ```bash
     cmake -B cmake-build-release -DCMAKE_BUILD_TYPE=Release && cmake --build cmake-build-release
     ```
   - **Run the program:**
     ```bash
     cd cmake-build-release && ./CFD_ML
     ```
     *(On Windows, use `CFD_ML.exe` instead of `./CFD_ML`.)*

---

### 1. Prepare the Dataset
If you are starting from raw data, run the Python data-cleaning script inside `PythonScripts_DataClean/` to generate `trainInput.csv` and `trainTarget.csv`:

```bash
cd PythonScripts_DataClean
python CleanData.py
```

> **Note:** The C program expects `../PythonScripts_DataClean/trainInput.csv` and `../PythonScripts_DataClean/trainTarget.csv` relative to the build directory (such as `cmake-build-debug/` or `cmake-build-release/`).

### 2. Build the C Program
Build the `CFD_ML` executable with CMake (or directly in CLion):

```bash
cmake -B cmake-build-release -DCMAKE_BUILD_TYPE=Release
cmake --build cmake-build-release
```

### 3. Run the CLI
Run the compiled `CFD_ML` executable from your build directory. You will see an interactive menu:

```text
--- Options ---
1) Load Model
2) Unload Model
3) Train Model
4) Benchmark Model
5) Save Model
6) Predict
0) Exit
```

#### Typical Workflow
1. Choose **3) Train Model** to load the normalized CSV dataset and train a new network.
2. Choose **4) Benchmark Model** to evaluate the trained model's accuracy.
3. Choose **5) Save Model** to save the trained weights and normalization parameters to disk.
4. Choose **1) Load Model** in future sessions to reload a saved model without retraining.
5. Choose **6) Predict** to run inference on new inputs.
6. Choose **0) Exit** to cleanly free memory and quit.

### Optional: GUI
If you prefer a graphical interface, you can launch `gui.py` with Python:

```bash
python gui.py
```
