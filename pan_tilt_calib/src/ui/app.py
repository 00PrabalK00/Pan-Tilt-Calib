from __future__ import annotations
import sys, yaml, json
from pathlib import Path
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QListWidget, QTabWidget, QFileDialog, QSpinBox, QDoubleSpinBox, QTextEdit
from PyQt6.QtCore import Qt
from src.ui.experiments import registry, flatten_grid
from src.ui.runner import RunWorker

class Main(QMainWindow):
    def __init__(self, cfg_path="config/default.yaml", out_root="runs"):
        super().__init__()
        self.setWindowTitle("Pan-Tilt Stereo Experiments")
        self.resize(1100, 720)
        self.out_root = Path(out_root)

        # Load cfg
        p = Path(cfg_path); 
        if not p.exists(): p = Path(__file__).resolve().parents[2] / cfg_path
        self.cfg = yaml.safe_load(p.read_text(encoding="utf-8"))

        self.tabs = QTabWidget(self); self.setCentralWidget(self.tabs)
        self.tabs.addTab(self._tab_live(),   "Live")
        self.tabs.addTab(self._tab_design(), "Design")
        self.tabs.addTab(self._tab_results(),"Results")

        self.worker = None

    # --- Tab: Live (Start/Stop launcher for dashboard script with log capture) ---
    def _tab_live(self):
        from PyQt6.QtCore import QProcess
        w = QWidget(); L = QVBoxLayout(w)
        self.live_status = QLabel("No script selected.")
        self.live_log = QTextEdit(); self.live_log.setReadOnly(True); self.live_log.setMinimumHeight(220)

        row = QHBoxLayout()
        btn_choose = QPushButton("Choose dashboard script (run_dashboard.py)")
        btn_start  = QPushButton("Start")
        btn_stop   = QPushButton("Stop")
        btn_start.setEnabled(False); btn_stop.setEnabled(False)
        row.addWidget(btn_choose); row.addWidget(btn_start); row.addWidget(btn_stop)
        L.addLayout(row)
        L.addWidget(self.live_status)
        L.addWidget(self.live_log)

        self._dash_path = None
        self._proc = None

        def choose():
            p, _ = QFileDialog.getOpenFileName(self, "Pick dashboard", "scripts", "Python (*.py)")
            if p:
                self._dash_path = p
                self.live_status.setText(f"Selected: {p}")
                btn_start.setEnabled(True)
        btn_choose.clicked.connect(choose)

        def start():
            if not self._dash_path or self._proc: return
            self._proc = QProcess(self)
            python = sys.executable
            work = Path(__file__).resolve().parents[2]
            self._proc.setWorkingDirectory(str(work))
            self._proc.start(python, [self._dash_path])
            self._proc.readyReadStandardOutput.connect(lambda: self._append_live(self._proc.readAllStandardOutput().data().decode(errors="ignore")))
            self._proc.readyReadStandardError.connect(lambda: self._append_live(self._proc.readAllStandardError().data().decode(errors="ignore")))
            self._proc.finished.connect(lambda *_: self._on_proc_finished())
            btn_stop.setEnabled(True)
            btn_start.setEnabled(False)
            self.live_status.setText("Running…")
        btn_start.clicked.connect(start)

        def stop():
            if self._proc:
                self._proc.kill()
        btn_stop.clicked.connect(stop)

        self._append_live = lambda s: self.live_log.append(s.rstrip("\n"))
        self._on_proc_finished = lambda : (self.live_status.setText("Stopped."),
                                           btn_stop.setEnabled(False),
                                           btn_start.setEnabled(True),
                                           setattr(self, "_proc", None))
        return w

    # --- Tab: Design (select an experiment, expand to grid -> queue -> run) ---
    def _tab_design(self):
        w=QWidget(); outer=QHBoxLayout(w)

        # left: list of presets
        self.exp_list = QListWidget()
        self.exp_defs = registry(self.cfg)
        for e in self.exp_defs: self.exp_list.addItem(f"{e.id} — {e.title}")
        outer.addWidget(self.exp_list, 2)

        # right: actions
        right = QVBoxLayout()
        self.btn_add = QPushButton("Add selected to queue")
        self.btn_run = QPushButton("Run queue")
        self.queue_label = QLabel("Queue: 0 jobs")
        right.addWidget(self.queue_label)
        right.addWidget(self.btn_add)
        right.addWidget(self.btn_run)
        right.addStretch(1)

        self.queue = []
        self.btn_add.clicked.connect(self._on_add)
        self.btn_run.clicked.connect(self._on_run)
        outer.addLayout(right, 1)
        return w

    def _on_add(self):
        idx = self.exp_list.currentRow()
        if idx < 0: return
        e = self.exp_defs[idx]
        combos = flatten_grid(e.grid)
        for i, ov in enumerate(combos, 1):
            self.queue.append({
                "name": f"{e.id}_{i}",
                "overrides": ov,
                "duration_sec": e.duration_sec
            })
        self.queue_label.setText(f"Queue: {len(self.queue)} jobs")

    def _on_run(self):
        if self.worker: return
        self.worker = RunWorker(self.cfg, self.queue, self.out_root)
        self.worker.progress.connect(lambda d: self._append_results(f"{d['stage']}: {d['msg']}"))
        self.worker.finished.connect(self._on_finished)
        self._append_results("Starting…")
        self.worker.start()

    # --- Tab: Results (simple log pane now; you can extend with a table + small plots) ---
    def _tab_results(self):
        w=QWidget(); L=QVBoxLayout(w)
        self.res_log = QLabel("Logs will appear here…")
        self.res_log.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.res_log.setWordWrap(True)
        L.addWidget(self.res_log)
        return w

    def _append_results(self, s):
        self.res_log.setText(self.res_log.text() + "\n" + s)

    def _on_finished(self, d):
        self._append_results(f"All done. Folder: {d['root']} (n={d['n']})")
        self.queue.clear()
        self.queue_label.setText("Queue: 0 jobs")
        self.worker = None

def main():
    app = QApplication(sys.argv)
    mw = Main()
    mw.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
