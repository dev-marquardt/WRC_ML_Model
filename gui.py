import queue
import shutil
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk

BASE_DIR = Path(__file__).resolve().parent
BUILD_DIR = BASE_DIR / "cmake-build-debug"
EXE_PATH = BUILD_DIR / "CFD_ML.exe"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
TEMP_MODEL_PATH = BASE_DIR / "temp.bin"

FEATURE_FIELDS = [
    ("Inner Radius (60 - 70)", "65.0"),
    ("Outer Radius (80 - 90)", "85.0"),
    ("Transition Length (96 - 175)", "135.0"),
    ("Connection Length (20 - 30)", "25.0"),
    ("Approach Angle (5 - 20)", "12.5"),
    ("Wall Thickness (5 - 10)", "7.5"),
    ("Transition Smoothness 1 (40 - 45)", "42.5"),
    ("Transition Smoothness 2 (30 - 35)", "32.5"),
    ("Radii Angle [rad] (0.175 - 1.047)", "0.6"),
    ("Outlet 2 Velocity [m/s] (0.1 - 30)", "15.0"),
    ("Inlet 1 Pressure [Pa] (101300 - 304000)", "200000.0"),
]
MATERIAL_PARAMS = {
    "Air": ["1.16", "1.832e-5"],
    "CO2": ["1.8393", "1.4675e-5"],
    "Nitrogen": ["1.1648", "1.7573e-5"],
    "Propane": ["1.865", "7.9877e-6"],
}
MATERIALS = list(MATERIAL_PARAMS.keys())

MENU_LINES = {
    "--- Options ---",
    "Options:",
    "1) Load Model",
    "2) Unload Model",
    "3) Train Model",
    "4) Benchmark Model",
    "5) Save Model",
    "6) Predict",
    "0) Exit",
}


class WaveRotorGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Wave Rotor CFD ML Demo")
        self.root.geometry("820x740")
        self.root.configure(bg="#f0f4f8")

        SAVED_MODELS_DIR.mkdir(exist_ok=True)
        self.output_queue: queue.Queue[str] = queue.Queue()
        self.proc = subprocess.Popen(
            [str(EXE_PATH)],
            cwd=str(BUILD_DIR),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        self._setup_style()
        self._build_ui()
        threading.Thread(target=self._read_output, daemon=True).start()
        self.root.after(100, self._poll_queue)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#f0f4f8")
        style.configure("TLabelframe", background="#ffffff", borderwidth=1, relief="solid")
        style.configure("TLabelframe.Label", background="#ffffff", foreground="#1e293b", font=("Segoe UI", 10, "bold"))
        style.configure("TLabel", background="#ffffff", foreground="#334155", font=("Segoe UI", 9))
        style.configure("TButton", font=("Segoe UI", 9, "bold"), padding=6)
        style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"), padding=6, background="#2563eb", foreground="#ffffff")
        style.map("Accent.TButton", background=[("active", "#1d4ed8")])

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#1e293b", padx=16, pady=12)
        header.pack(fill="x")
        tk.Label(
            header, text="Wave Rotor CFD Neural Network", bg="#1e293b", fg="#ffffff", font=("Segoe UI", 14, "bold")
        ).pack(anchor="w")
        tk.Label(
            header, text="Train, benchmark, and predict Pressure Drop [Pa]", bg="#1e293b", fg="#94a3b8", font=("Segoe UI", 9)
        ).pack(anchor="w")

        btn_frame = ttk.LabelFrame(self.root, text="Model Controls", padding=10)
        btn_frame.pack(fill="x", padx=12, pady=(10, 6))

        self.model_var = tk.StringVar()
        self.model_combo = ttk.Combobox(btn_frame, textvariable=self.model_var, state="readonly", width=20)
        self.model_combo.pack(side="left", padx=(0, 4))
        self._refresh_models()

        ttk.Button(btn_frame, text="Load Model", command=self._load_selected_model).pack(side="left", padx=4)
        ttk.Button(btn_frame, text="Unload Model", command=lambda: self._send("2")).pack(side="left", padx=4)
        ttk.Button(btn_frame, text="Train Model", command=lambda: self._send("3")).pack(side="left", padx=4)
        ttk.Button(btn_frame, text="Benchmark Model", command=lambda: self._send("4")).pack(side="left", padx=4)
        ttk.Button(btn_frame, text="Save Model", command=self._save_named_model).pack(side="left", padx=4)

        pred_frame = ttk.LabelFrame(self.root, text="Predict Pressure Drop [Pa]", padding=10)
        pred_frame.pack(fill="x", padx=12, pady=6)

        self.entries: list[ttk.Entry] = []
        for idx, (name, default_val) in enumerate(FEATURE_FIELDS):
            row, col = divmod(idx, 2)
            ttk.Label(pred_frame, text=name).grid(row=row, column=col * 2, sticky="w", padx=6, pady=3)
            entry = ttk.Entry(pred_frame, width=15)
            entry.insert(0, default_val)
            entry.grid(row=row, column=col * 2 + 1, sticky="w", padx=6, pady=3)
            self.entries.append(entry)

        mat_row = (len(FEATURE_FIELDS) + 1) // 2
        ttk.Label(pred_frame, text="Material").grid(row=mat_row, column=0, sticky="w", padx=6, pady=6)
        self.material_var = tk.StringVar(value=MATERIALS[0])
        ttk.Combobox(
            pred_frame,
            textvariable=self.material_var,
            values=MATERIALS,
            state="readonly",
            width=13,
        ).grid(row=mat_row, column=1, sticky="w", padx=6, pady=6)

        ttk.Button(pred_frame, text="Run Predict", style="Accent.TButton", command=self._run_predict).grid(
            row=mat_row, column=2, sticky="w", padx=6, pady=6
        )

        self.pred_result_var = tk.StringVar(value="Predicted Output: --")
        tk.Label(
            pred_frame,
            textvariable=self.pred_result_var,
            bg="#ffffff",
            fg="#0f766e",
            font=("Segoe UI", 10, "bold"),
        ).grid(row=mat_row, column=3, sticky="w", padx=6, pady=6)

        log_frame = ttk.LabelFrame(self.root, text="Model Output", padding=10)
        log_frame.pack(fill="both", expand=True, padx=12, pady=(6, 12))

        self.log_text = tk.Text(
            log_frame,
            wrap="word",
            height=14,
            bg="#0f172a",
            fg="#e2e8f0",
            font=("Consolas", 9),
            relief="flat",
            padx=8,
            pady=8,
        )
        self.log_text.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        scroll.pack(side="right", fill="y")
        self.log_text.configure(yscrollcommand=scroll.set)

    def _refresh_models(self) -> None:
        models = sorted(p.name for p in SAVED_MODELS_DIR.glob("*.bin"))
        self.model_combo["values"] = models
        if models and self.model_var.get() not in models:
            self.model_var.set(models[0])
        elif not models:
            self.model_var.set("")

    def _load_selected_model(self) -> None:
        name = self.model_var.get()
        if not name:
            messagebox.showinfo("Load Model", "No saved models found in saved_models/.")
            return
        shutil.copy2(SAVED_MODELS_DIR / name, TEMP_MODEL_PATH)
        self._send("1")

    def _save_named_model(self) -> None:
        name = simpledialog.askstring("Save Model", "Enter a name for the model:")
        if not name:
            return
        clean_name = name.strip()
        if not clean_name.endswith(".bin"):
            clean_name += ".bin"
        self._send("5")
        self.root.after(300, lambda: self._finalize_save(clean_name))

    def _finalize_save(self, filename: str) -> None:
        if TEMP_MODEL_PATH.exists():
            shutil.copy2(TEMP_MODEL_PATH, SAVED_MODELS_DIR / filename)
            self._refresh_models()
            self.model_var.set(filename)
            self.log_text.insert("end", f"Saved model as saved_models/{filename}\n\n")
            self.log_text.see("end")

    def _send(self, text: str) -> None:
        if self.proc.stdin and self.proc.poll() is None:
            self.proc.stdin.write(text + "\n")
            self.proc.stdin.flush()

    def _run_predict(self) -> None:
        values = [e.get().strip() or "0.0" for e in self.entries]
        mat = self.material_var.get()
        mat_params = MATERIAL_PARAMS[mat]
        self._send("6")
        self._send(" ".join(values + mat_params))

    def _read_output(self) -> None:
        if not self.proc.stdout:
            return
        for line in self.proc.stdout:
            self.output_queue.put(line)

    def _poll_queue(self) -> None:
        while not self.output_queue.empty():
            line = self.output_queue.get_nowait()
            stripped = line.strip()
            if stripped in ("--- Options ---", "Options:"):
                if self.log_text.get("1.0", "end-1c").strip():
                    self.log_text.insert("end", "\n")
                continue
            if stripped in MENU_LINES or (stripped.startswith("Enter ") and stripped.endswith(" input values:")):
                continue
            if stripped.startswith("Predicted Output:"):
                self.pred_result_var.set(stripped)
            self.log_text.insert("end", line)
            self.log_text.see("end")
        self.root.after(100, self._poll_queue)

    def _on_close(self) -> None:
        try:
            self._send("0")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    WaveRotorGUI(root)
    root.mainloop()
