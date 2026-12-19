"""French tkinter desktop interface for one-click real-time modeling."""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from demo_dataset import resolve_demo_run_seed
from desktop_launcher import APP_NAME, icon_path
from desktop_worker import ModelingRequest, ModelingWorker
from train_model import TrainingResult
from ui_helpers import (
    build_account_frame,
    default_account_values,
    kpi_cards,
    persist_training_result,
    risk_indicators,
    risk_verdict,
    score_feature_frame,
)

BG = "#f8fafc"
CARD = "#ffffff"
ACCENT = "#5b4b8a"
TEXT = "#1f2937"
MUTED = "#6b7280"


class DesktopApp:
    """Native desktop window centered on a single Modéliser action."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.worker = ModelingWorker()
        self.result: TrainingResult | None = None
        self.csv_path: str | None = None
        self.last_run_seed: int | None = None
        self.live_history: list[tuple[int, float]] = []
        self._chart_dirty = False
        self._poll_after: str | None = None
        self._configure_root()
        self._build()
        self._set_idle_state()

    def _configure_root(self) -> None:
        self.root.title(APP_NAME)
        self.root.geometry("1180x900")
        self.root.minsize(1000, 780)
        self.root.configure(bg=BG)
        icon = icon_path()
        if icon.exists():
            try:
                self.root.iconbitmap(default=str(icon))
            except tk.TclError:
                pass

    def _build(self) -> None:
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=28, pady=(22, 8))
        tk.Label(
            header,
            text="Prédicteur de liquidation Aave",
            font=("Segoe UI", 22, "bold"),
            bg=BG,
            fg=TEXT,
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Un clic sur Modéliser lance une modélisation complète, sans configuration.",
            font=("Segoe UI", 11),
            bg=BG,
            fg=MUTED,
        ).pack(anchor="w", pady=(4, 0))

        actions = tk.Frame(self.root, bg=BG)
        actions.pack(fill="x", padx=28, pady=12)
        self.model_button = tk.Button(
            actions,
            text="Modéliser",
            font=("Segoe UI", 16, "bold"),
            bg=ACCENT,
            fg="white",
            activebackground="#4c3d78",
            activeforeground="white",
            relief="flat",
            padx=28,
            pady=10,
            command=self.start_modeling,
        )
        self.model_button.pack(side="left")
        self.stop_button = tk.Button(
            actions,
            text="Arrêter",
            font=("Segoe UI", 12),
            bg="#e5e7eb",
            fg=TEXT,
            relief="flat",
            padx=18,
            pady=10,
            command=self.stop_modeling,
        )
        self.stop_button.pack(side="left", padx=(12, 0))
        self.status_var = tk.StringVar(value="Prêt. Le jeu de démonstration sera utilisé.")
        tk.Label(
            actions,
            textvariable=self.status_var,
            font=("Segoe UI", 11),
            bg=BG,
            fg=TEXT,
        ).pack(side="left", padx=16)
        self.timer_var = tk.StringVar(value="")
        tk.Label(
            actions,
            textvariable=self.timer_var,
            font=("Segoe UI", 11),
            bg=BG,
            fg=MUTED,
        ).pack(side="right")

        self.progress = ttk.Progressbar(self.root, maximum=100, mode="determinate")
        self.progress.pack(fill="x", padx=28, pady=(0, 10))

        self.advanced_toggle = tk.Button(
            self.root,
            text="Paramètres avancés ▸",
            command=self.toggle_advanced,
            relief="flat",
            bg=BG,
            fg=MUTED,
            anchor="w",
        )
        self.advanced_toggle.pack(fill="x", padx=28)
        self.advanced = ttk.LabelFrame(self.root, text="Paramètres avancés")
        self._build_advanced()
        self.advanced_visible = False

        export_row = tk.Frame(self.root, bg=BG)
        export_row.pack(side="bottom", fill="x", padx=28, pady=(0, 16))
        self.export_model_button = tk.Button(
            export_row, text="Exporter le modèle", command=self.export_model, relief="flat"
        )
        self.export_model_button.pack(side="left")
        self.export_pred_button = tk.Button(
            export_row,
            text="Exporter les prédictions",
            command=self.export_predictions,
            relief="flat",
        )
        self.export_pred_button.pack(side="left", padx=8)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=28, pady=(0, 8))
        left = tk.Frame(body, bg=CARD, highlightbackground="#e5e7eb", highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        right = tk.Frame(body, bg=CARD, highlightbackground="#e5e7eb", highlightthickness=1)
        right.pack(side="right", fill="both", expand=True)

        tk.Label(
            left,
            text="Suivi en temps réel",
            font=("Segoe UI", 12, "bold"),
            bg=CARD,
            fg=TEXT,
        ).pack(anchor="w", padx=12, pady=(10, 4))
        self.feed = tk.Text(left, height=12, wrap="word", font=("Consolas", 10), relief="flat")
        self.feed.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.live_figure = Figure(figsize=(5.0, 2.0), dpi=100)
        self.live_axis = self.live_figure.add_subplot(111)
        self.live_canvas = FigureCanvasTkAgg(self.live_figure, master=left)
        self.live_canvas.get_tk_widget().pack(fill="x", padx=8, pady=(0, 10))
        self._draw_live_chart()

        tk.Label(
            right,
            text="Résultats",
            font=("Segoe UI", 12, "bold"),
            bg=CARD,
            fg=TEXT,
        ).pack(anchor="w", padx=12, pady=(10, 4))
        self.kpi_var = tk.StringVar(value="Les indicateurs apparaîtront ici après la modélisation.")
        tk.Label(
            right,
            textvariable=self.kpi_var,
            justify="left",
            font=("Segoe UI", 10),
            bg=CARD,
            fg=TEXT,
        ).pack(anchor="w", padx=12)
        self.result_figure = Figure(figsize=(5.0, 1.7), dpi=100)
        self.result_axis = self.result_figure.add_subplot(111)
        self.result_canvas = FigureCanvasTkAgg(self.result_figure, master=right)
        self.result_canvas.get_tk_widget().pack(fill="x", padx=8, pady=8)

        score_box = tk.LabelFrame(right, text="Scorer un compte")
        score_box.pack(fill="x", padx=12, pady=(0, 12))
        self.score_vars = {
            "total_collateral_usd": tk.StringVar(value="12500"),
            "total_debt_usd": tk.StringVar(value="7800"),
            "health_factor": tk.StringVar(value="1.18"),
            "ltv": tk.StringVar(value="0.62"),
        }
        row = tk.Frame(score_box)
        row.pack(fill="x", padx=8, pady=6)
        for label, key in (
            ("Collatéral USD", "total_collateral_usd"),
            ("Dette USD", "total_debt_usd"),
            ("Health Factor", "health_factor"),
            ("LTV", "ltv"),
        ):
            cell = tk.Frame(row)
            cell.pack(side="left", padx=4)
            tk.Label(cell, text=label, font=("Segoe UI", 8)).pack(anchor="w")
            tk.Entry(cell, textvariable=self.score_vars[key], width=10).pack()
        self.score_button = tk.Button(
            score_box,
            text="Scorer",
            command=self.score_account,
            relief="flat",
            bg="#e5e7eb",
        )
        self.score_button.pack(anchor="w", padx=8, pady=(0, 6))
        self.score_result = tk.Text(
            score_box, height=6, wrap="word", relief="flat", font=("Segoe UI", 9)
        )
        self.score_result.insert("1.0", "Entraînez d'abord un modèle.")
        self.score_result.configure(state="disabled")
        self.score_result.pack(fill="x", padx=10, pady=(0, 8))

    def _build_advanced(self) -> None:
        self.source_var = tk.StringVar(value="demo")
        self.search_var = tk.StringVar(value="fast")
        self.split_var = tk.StringVar(value="temporal")
        self.calibrate_var = tk.BooleanVar(value=True)
        self.fn_cost_var = tk.StringVar(value="5")
        self.fp_cost_var = tk.StringVar(value="1")
        self.seed_var = tk.StringVar(value="42")
        self.random_draw_var = tk.BooleanVar(value=True)
        self.api_key_var = tk.StringVar(value="")
        self.max_pages_var = tk.StringVar(value="5")

        row1 = tk.Frame(self.advanced)
        row1.pack(fill="x", padx=8, pady=6)
        tk.Label(row1, text="Source").pack(side="left")
        self.source_combo = ttk.Combobox(
            row1,
            textvariable=self.source_var,
            values=("demo", "csv", "live"),
            width=10,
            state="readonly",
        )
        self.source_combo.pack(side="left", padx=6)
        self.source_combo.bind("<<ComboboxSelected>>", lambda _event: self._sync_seed_controls())
        tk.Button(row1, text="Choisir un CSV", command=self.choose_csv).pack(side="left", padx=6)
        tk.Label(row1, text="Recherche").pack(side="left", padx=(16, 0))
        ttk.Combobox(
            row1,
            textvariable=self.search_var,
            values=("fast", "full"),
            width=8,
            state="readonly",
        ).pack(side="left", padx=6)
        tk.Label(row1, text="Split").pack(side="left")
        ttk.Combobox(
            row1,
            textvariable=self.split_var,
            values=("temporal", "stratified"),
            width=12,
            state="readonly",
        ).pack(side="left", padx=6)

        row2 = tk.Frame(self.advanced)
        row2.pack(fill="x", padx=8, pady=(0, 8))
        tk.Checkbutton(row2, text="Calibrer les probabilités", variable=self.calibrate_var).pack(
            side="left"
        )
        tk.Label(row2, text="Coût FN").pack(side="left", padx=(12, 4))
        tk.Entry(row2, textvariable=self.fn_cost_var, width=6).pack(side="left")
        tk.Label(row2, text="Coût FP").pack(side="left", padx=(12, 4))
        tk.Entry(row2, textvariable=self.fp_cost_var, width=6).pack(side="left")
        tk.Label(row2, text="Seed").pack(side="left", padx=(12, 4))
        self.seed_entry = tk.Entry(row2, textvariable=self.seed_var, width=10)
        self.seed_entry.pack(side="left")
        tk.Label(row2, text="Clé Graph").pack(side="left", padx=(12, 4))
        tk.Entry(row2, textvariable=self.api_key_var, width=18, show="*").pack(side="left")
        tk.Label(row2, text="Pages").pack(side="left", padx=(12, 4))
        tk.Entry(row2, textvariable=self.max_pages_var, width=5).pack(side="left")

        row3 = tk.Frame(self.advanced)
        row3.pack(fill="x", padx=8, pady=(0, 8))
        self.random_draw_check = tk.Checkbutton(
            row3,
            text="Nouveau tirage aléatoire à chaque lancement",
            variable=self.random_draw_var,
            command=self._sync_seed_controls,
        )
        self.random_draw_check.pack(side="left")
        self._sync_seed_controls()

    def _fresh_demo_draw_enabled(self) -> bool:
        return self.source_var.get() == "demo" and bool(self.random_draw_var.get())

    def _sync_seed_controls(self) -> None:
        demo_source = self.source_var.get() == "demo"
        if demo_source:
            self.random_draw_check.configure(state="normal")
        else:
            self.random_draw_check.configure(state="disabled")
        if self._fresh_demo_draw_enabled():
            self.seed_entry.configure(state="disabled")
        else:
            self.seed_entry.configure(state="normal")

    def toggle_advanced(self) -> None:
        if self.advanced_visible:
            self.advanced.pack_forget()
            self.advanced_toggle.configure(text="Paramètres avancés ▸")
            self.advanced_visible = False
        else:
            self.advanced.pack(fill="x", padx=28, pady=(0, 10), after=self.advanced_toggle)
            self.advanced_toggle.configure(text="Paramètres avancés ▾")
            self.advanced_visible = True

    def choose_csv(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if path:
            self.csv_path = path
            self.source_var.set("csv")
            self._sync_seed_controls()
            self.status_var.set(f"CSV sélectionné : {Path(path).name}")

    def _resolved_run_seed(self) -> int:
        raw_seed = (self.seed_var.get() or "42").strip()
        try:
            fixed_seed = int(raw_seed)
        except ValueError as error:
            raise ValueError("Le seed doit être un entier.") from error
        seed = resolve_demo_run_seed(
            fresh_draw=self._fresh_demo_draw_enabled(),
            fixed_seed=fixed_seed,
        )
        self.seed_var.set(str(seed))
        self.last_run_seed = seed
        return seed

    def _request_from_form(self) -> ModelingRequest:
        train_ratio = 0.70
        val_ratio = 0.15
        seed = self._resolved_run_seed()
        return ModelingRequest(
            data_source=self.source_var.get(),
            csv_path=self.csv_path,
            graph_api_key=self.api_key_var.get().strip() or None,
            live_max_pages=int(self.max_pages_var.get() or 5),
            demo_seed=seed,
            split_strategy=self.split_var.get(),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=round(1.0 - train_ratio - val_ratio, 2),
            false_negative_cost=float(self.fn_cost_var.get() or 5),
            false_positive_cost=float(self.fp_cost_var.get() or 1),
            calibrate=bool(self.calibrate_var.get()),
            search_preset=self.search_var.get(),
            random_state=seed,
        )

    def start_modeling(self) -> None:
        if self.worker.running:
            return
        try:
            request = self._request_from_form()
        except ValueError as error:
            messagebox.showerror(APP_NAME, str(error))
            return
        self.result = None
        self.live_history = []
        self.feed.delete("1.0", "end")
        self.kpi_var.set("Modélisation en cours...")
        self.progress["value"] = 0
        self._append_feed("Démarrage de la modélisation")
        self._append_feed(f"Seed utilisé : {request.random_state}")
        self.status_var.set(f"Modélisation en cours (seed {request.random_state})")
        self._set_running_state()
        self.worker.start(request)
        self._poll_worker()
        self.root.after(50, self._heartbeat)

    def stop_modeling(self) -> None:
        if self.worker.running:
            self.worker.cancel()
            self.status_var.set("Arrêt en cours...")

    def _heartbeat(self) -> None:
        if not self.worker.running and self.worker.result is None and self.worker.error is None:
            self.worker.collect_result()
        if self.worker.running:
            self.root.after(50, self._heartbeat)
            if self.worker.started_at is not None:
                elapsed = time.time() - self.worker.started_at
                self.timer_var.set(f"{elapsed:.1f}s")
            event = self.worker.poll_event()
            handled = 0
            while event is not None and handled < 12:
                self._handle_event(event)
                handled += 1
                event = self.worker.poll_event()
            if getattr(self, "_chart_dirty", False):
                try:
                    self._draw_live_chart()
                except Exception:
                    pass
                self._chart_dirty = False

    def _poll_worker(self) -> None:
        event = self.worker.poll_event()
        while event is not None:
            self._handle_event(event)
            event = self.worker.poll_event()
        if self.worker.running:
            elapsed = 0.0
            if self.worker.started_at is not None:
                elapsed = time.time() - self.worker.started_at
            self.timer_var.set(f"{elapsed:.1f}s")
            self.root.update_idletasks()
            self._poll_after = self.root.after(50, self._poll_worker)
        else:
            self.timer_var.set("")
            event = self.worker.poll_event()
            while event is not None:
                self._handle_event(event)
                event = self.worker.poll_event()
            self.worker.join(timeout=0.1)
            if self.worker.result is not None:
                self.result = self.worker.result
                self._show_results(self.result)
            elif self.worker.error and self.worker.error != "cancelled":
                self.kpi_var.set(self.worker.error)
            self._set_idle_state()

    def _handle_event(self, event: dict[str, Any]) -> None:
        message = str(event.get("message") or event.get("stage") or "")
        if message:
            self.status_var.set(message)
            if not event.get("iteration_event") and event.get("stage") != "done":
                self._append_feed(message)
        progress = event.get("progress")
        if isinstance(progress, int | float):
            self.progress["value"] = max(0, min(100, float(progress) * 100))
        if event.get("stage") == "training" and event.get("val_pr_auc") is not None:
            iteration = int(event.get("iteration") or len(self.live_history) + 1)
            self.live_history.append((iteration, float(event["val_pr_auc"])))
            self._chart_dirty = True
        if event.get("stage") == "error":
            messagebox.showerror(APP_NAME, message)
        if event.get("stage") == "complete" and event.get("result") is not None:
            self.result = event["result"]

    def _append_feed(self, message: str) -> None:
        self.feed.insert("end", message + "\n")
        self.feed.see("end")

    def _draw_live_chart(self) -> None:
        self.live_axis.clear()
        self.live_axis.set_title("PR-AUC validation en direct")
        self.live_axis.set_xlabel("Itération")
        self.live_axis.set_ylabel("PR-AUC")
        if self.live_history:
            xs = [item[0] for item in self.live_history]
            ys = [item[1] for item in self.live_history]
            self.live_axis.plot(xs, ys, color=ACCENT, linewidth=2)
        self.live_axis.grid(True, alpha=0.25)
        self.live_canvas.draw_idle()

    def _show_results(self, result: TrainingResult) -> None:
        cards = kpi_cards(result.metadata)
        self.kpi_var.set(
            "\n".join(
                [
                    f"PR-AUC : {cards['pr_auc']:.3f}",
                    f"ROC-AUC : {cards['roc_auc']:.3f}",
                    f"Seuil optimal : {cards['threshold']:.2f}",
                    f"Précision / rappel / F1 : {cards['precision']:.3f} / "
                    f"{cards['recall']:.3f} / {cards['f1']:.3f}",
                    f"Coût métier test : {cards['business_cost']:.1f}",
                    f"Baseline toujours négatif : {cards['always_negative_cost']:.1f}",
                    f"Baseline toujours positif : {cards['always_positive_cost']:.1f}",
                    f"Seed : {self.last_run_seed if self.last_run_seed is not None else 'n/a'}",
                ]
            )
        )
        riskiest = result.test_predictions.sort_values(
            "calibrated_probability", ascending=False
        ).head(5)
        self._append_feed("Comptes les plus à risque :")
        for _, row in riskiest.iterrows():
            account = row.get("account_id", "?")
            proba = float(row["calibrated_probability"])
            self._append_feed(f"  {account} · p={proba:.3f}")
        curve = result.diagnostics.get("precision_recall_curve") or {}
        self.result_axis.clear()
        self.result_axis.set_title("Courbe précision-rappel (test)")
        if curve.get("recall") and curve.get("precision"):
            self.result_axis.plot(curve["recall"], curve["precision"], color=ACCENT)
        self.result_axis.set_xlim(0, 1)
        self.result_axis.set_ylim(0, 1.05)
        self.result_axis.grid(True, alpha=0.25)
        self.result_figure.tight_layout()
        self.result_canvas.draw_idle()
        self._set_score_text("Modèle prêt. Vous pouvez scorer un compte.")

    def score_account(self) -> None:
        if self.result is None:
            messagebox.showinfo(APP_NAME, "Lancez d'abord une modélisation.")
            return
        values = default_account_values()
        try:
            for key, variable in self.score_vars.items():
                values[key] = float(variable.get())
        except ValueError:
            messagebox.showerror(APP_NAME, "Les champs du compte doivent être numériques.")
            return
        account = build_account_frame(values)
        threshold = float(self.result.metadata["threshold"])
        scored = score_feature_frame(account, self.result.model, self.result.calibrator, threshold)
        probability = float(scored.iloc[0]["calibrated_probability"])
        verdict = {
            "High risk": "Risque élevé",
            "Watch": "À surveiller",
            "Lower risk": "Risque plus faible",
        }.get(risk_verdict(probability, threshold), risk_verdict(probability, threshold))
        notes = risk_indicators(scored.iloc[0], probability, threshold)
        translated = []
        for note in notes:
            if "below the decision threshold" in note:
                translated.append("La probabilité calibrée est sous le seuil de décision.")
            elif "at or above the decision threshold" in note:
                translated.append("La probabilité calibrée atteint ou dépasse le seuil.")
            else:
                translated.append(note)
        self._set_score_text(
            f"Probabilité calibrée : {probability:.3f}\n"
            f"Seuil : {threshold:.2f}\n"
            f"Verdict : {verdict}\n" + "\n".join(translated)
        )

    def _set_score_text(self, text: str) -> None:
        self.score_result.configure(state="normal")
        self.score_result.delete("1.0", "end")
        self.score_result.insert("1.0", text)
        self.score_result.configure(state="disabled")

    def export_model(self) -> None:
        if self.result is None:
            messagebox.showinfo(APP_NAME, "Aucun modèle à exporter.")
            return
        from desktop_launcher import default_artifacts_dir

        persist_training_result(self.result, default_artifacts_dir())
        messagebox.showinfo(APP_NAME, "Modèle enregistré dans artifacts/.")

    def export_predictions(self) -> None:
        if self.result is None:
            messagebox.showinfo(APP_NAME, "Aucune prédiction à exporter.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialfile="predictions_test.csv",
        )
        if path:
            self.result.test_predictions.to_csv(path, index=False)
            messagebox.showinfo(APP_NAME, f"Prédictions exportées vers {path}")

    def _set_running_state(self) -> None:
        self.model_button.configure(state="disabled")
        self.stop_button.configure(state="normal")

    def _set_idle_state(self) -> None:
        self.model_button.configure(state="normal")
        self.stop_button.configure(state="disabled")


def launch_desktop() -> None:
    root = tk.Tk()
    DesktopApp(root)
    root.mainloop()
