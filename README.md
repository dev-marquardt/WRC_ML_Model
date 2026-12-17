# WRC ML Model (`CFD_ML`)

A lightweight neural network written in C for training, benchmarking, saving/loading, and running predictions on tabular CFD data, paired with Python scripts for data preparation and an optional GUI.

---

## Project Structure

- `main.c` — Interactive CLI entry point for loading, training, benchmarking, saving, and predicting.
- `Model.c` / `Model.h` — Neural network layer creation, training, prediction, and benchmarking.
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
1. Open the project folder in **CLion**—it will detect `CMakeLists.txt` and configure the project automatically.
2. *(Recommended for faster training)* Switch the build profile from **Debug** to **Release** in the top toolbar.
3. Select the `CFD_ML` target and click **Run** (the green play button).
4. *(Optional)* If you want to run `CleanData.py` or `gui.py` inside CLion, set the project Python interpreter to `.venv` in **Settings → Build, Execution, Deployment → Python Interpreter**.

### Option B: Using Visual Studio Code
1. Install **Python**, **CMake**, and a **C compiler** (see the install steps in Option C below).
2. Open the project folder in **VS Code** and install these extensions from the Extensions sidebar:
   - **C/C++** (Microsoft)
   - **CMake Tools** (Microsoft)
   - **Python** (Microsoft)
3. Press `Ctrl+Shift+P` (or `Cmd+Shift+P` on Mac), run **CMake: Configure**, and select your compiler.
4. Click the **Run** (play) button on the bottom status bar—or open the VS Code terminal (`Ctrl+~`) and run the two commands in Option C.

### Option C: Without an IDE (Simple Terminal Setup)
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

---

## Saved Models (`saved_models/`)

The top 10 pre-trained model checkpoints (ranked by unseen test-set accuracy, then lowest MSE on `testInput.csv` / `testTarget.csv`) are stored in `saved_models/`. Each filename follows the format:

`model_<H1>x<H2>_<epochs>ep_<learning_rate>lr_mse<MSE>_acc<Accuracy>.bin`

- **`H1xH2`**: Hidden layer sizes (`13 -> H1 -> H2 -> 1`)
- **`ep`**: Number of training epochs
- **`lr`**: Learning rate
- **`mse`**: Unseen test-set Mean Squared Error (unnormalized, in $\text{Pa}^2$ — lower is better)
- **`acc`**: Unseen test-set binary accuracy

To use any saved model in the CLI, copy it to `temp.bin` in the project root and select **1) Load Model**.

| Rank | File | Architecture | Epochs | Learning Rate | Test MSE (Unseen) | Test Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `model_10x8x4_600ep_0.007lr_mse10.20982_acc99.22.bin` | `13 -> 10 -> 8 -> 4 -> 1` | 600 | 0.007 | 10.20982 | **99.22%** |
| 2 | `model_10x6_400ep_0.01lr_mse9.91843_acc94.53.bin` | `13 -> 10 -> 6 -> 1` | 400 | 0.01 | **9.91843** | 94.53% |
| 3 | `model_16x16_400ep_0.01lr_mse11.06862_acc94.53.bin` | `13 -> 16 -> 16 -> 1` | 400 | 0.01 | 11.06862 | 94.53% |
| 4 | `model_16x6_2500ep_0.0015lr_mse12.92433_acc94.53.bin` | `13 -> 16 -> 6 -> 1` | 2500 | 0.0015 | 12.92433 | 94.53% |
| 5 | `model_16x10x5_600ep_0.007lr_mse12.98827_acc94.53.bin` | `13 -> 16 -> 10 -> 5 -> 1` | 600 | 0.007 | 12.98827 | 94.53% |
| 6 | `model_16x6_600ep_0.007lr_mse16.75565_acc94.53.bin` | `13 -> 16 -> 6 -> 1` | 600 | 0.007 | 16.75565 | 94.53% |
| 7 | `model_8x6_600ep_0.008lr_mse18.07802_acc94.53.bin` | `13 -> 8 -> 6 -> 1` | 600 | 0.008 | 18.07802 | 94.53% |
| 8 | `model_16x8_700ep_0.006lr_mse13.28425_acc93.75.bin` | `13 -> 16 -> 8 -> 1` | 700 | 0.006 | 13.28425 | 93.75% |
| 9 | `model_16x6_600ep_0.007lr_mse18.02597_acc93.75.bin` | `13 -> 16 -> 6 -> 1` | 600 | 0.007 | 18.02597 | 93.75% |
| 10 | `model_14x7_700ep_0.006lr_mse11.25162_acc92.19.bin` | `13 -> 14 -> 7 -> 1` | 700 | 0.006 | 11.25162 | 92.19% |
