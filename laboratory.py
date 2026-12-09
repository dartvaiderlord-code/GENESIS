"""Operator-controlled desktop laboratory for GENESIS 1.0."""
import argparse
from pathlib import Path
import queue
import threading
import webbrowser

import genesis
import life
import teacher


def main():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("genesis-state.json"))
    args = parser.parse_args()
    state_path = args.state.resolve()
    report_path = state_path.with_name(state_path.stem + "-report.html")
    root = tk.Tk()
    root.title("GENESIS • Laboratory 1.0")
    root.geometry("570x430")
    root.minsize(480, 390)
    style = ttk.Style(root)
    style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"))
    style.configure("Metric.TLabel", font=("Segoe UI", 16))
    frame = ttk.Frame(root, padding=22)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="GENESIS", style="Title.TLabel").pack(anchor="w")
    ttk.Label(frame, text="Локальная лаборатория · 1.0").pack(anchor="w", pady=(0, 14))
    status = tk.StringVar(value="Остановлен")
    age = tk.StringVar(value="Цикл: —")
    identity = tk.StringVar(value="Экземпляр: —")
    ttk.Label(frame, textvariable=status, style="Metric.TLabel").pack(anchor="w")
    ttk.Label(frame, textvariable=age).pack(anchor="w", pady=4)
    ttk.Label(frame, textvariable=identity, wraplength=500).pack(anchor="w")
    opts = ttk.Frame(frame)
    opts.pack(fill="x", pady=14)
    duration = tk.StringVar(value="300")
    cycles = tk.StringVar(value="1000")
    duty = tk.StringVar(value="15")
    for row, (label, var) in enumerate((("Максимум секунд", duration),
                                        ("Максимум циклов", cycles),
                                        ("Целевая доля CPU, % одного ядра", duty))):
        ttk.Label(opts, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(opts, textvariable=var, width=12).grid(row=row, column=1, sticky="e")
    opts.columnconfigure(0, weight=1)
    events = queue.Queue()
    worker = None
    stop = None
    lesson = None
    closing = False

    def choose_lesson():
        nonlocal lesson
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if path:
            try:
                candidate = teacher.read_lesson(Path(path))
                teacher.validate(candidate)
                lesson = candidate
                status.set("Урок выбран; будет принят при запуске")
            except Exception as exc:
                messagebox.showerror("Урок не принят", str(exc))

    def open_report():
        if report_path.exists():
            webbrowser.open(report_path.as_uri())
        else:
            messagebox.showinfo("Отчёт", "Сначала запустите сеанс.")

    def start():
        nonlocal worker, stop, lesson
        if worker and worker.is_alive():
            return
        try:
            n, seconds, fraction = int(cycles.get()), float(duration.get()), float(duty.get()) / 100
            if not (1 <= n <= life.MAX_CYCLES and 0 < seconds <= life.MAX_SECONDS and .01 <= fraction <= .5):
                raise ValueError("Циклы: 1–10000; секунды: 1–3600; CPU: 1–50%.")
        except ValueError as exc:
            messagebox.showerror("Параметры", str(exc))
            return
        stop = threading.Event()
        selected_lesson = lesson
        lesson = None
        def job():
            try:
                life.run(state_path, report_path, cycles=n, seconds=seconds,
                         duty=fraction, stop=stop, lesson=selected_lesson,
                         notify=lambda info: events.put(("progress", info)))
            except Exception as exc:
                events.put(("error", str(exc)))
            finally:
                events.put(("done", None))
        start_button.configure(state="disabled")
        lesson_button.configure(state="disabled")
        stop_button.configure(state="normal")
        status.set("Запуск…")
        worker = threading.Thread(target=job, daemon=False)
        worker.start()

    def request_stop():
        if stop:
            stop.set()
            status.set("Остановка после текущего цикла…")
            stop_button.configure(state="disabled")

    def close():
        nonlocal closing
        closing = True
        if worker and worker.is_alive():
            request_stop()
        else:
            root.destroy()

    def poll():
        while True:
            try:
                kind, data = events.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                identity.set("Экземпляр: " + data["identity"])
                age.set(f"Цикл: {data['age']}  •  Систематизаций: {data['reflections']}")
                status.set({"running": "Исследование", "operator_stop": "Остановлен",
                            "cycle_limit": "Лимит циклов", "time_limit": "Лимит времени",
                            "state_size_limit": "Лимит размера памяти"}.get(data["status"], data["status"]))
            elif kind == "error":
                status.set("Ошибка; последнее сохранение не удалено")
                if not closing:
                    messagebox.showerror("GENESIS", data)
            elif kind == "done":
                if not closing:
                    start_button.configure(state="normal")
                    lesson_button.configure(state="normal")
                    stop_button.configure(state="disabled")
        if closing and (worker is None or not worker.is_alive()):
            root.destroy()
            return
        root.after(100, poll)

    controls = ttk.Frame(frame)
    controls.pack(fill="x", pady=6)
    start_button = ttk.Button(controls, text="Запустить", command=start)
    start_button.pack(side="left", padx=(0, 6))
    stop_button = ttk.Button(controls, text="Стоп", command=request_stop, state="disabled")
    stop_button.pack(side="left", padx=6)
    ttk.Button(controls, text="Отчёт", command=open_report).pack(side="left", padx=6)
    lesson_button = ttk.Button(controls, text="Урок JSON", command=choose_lesson)
    lesson_button.pack(side="left", padx=6)
    ttk.Label(frame, text="Состояние сохраняется локально. Отчёт обновляется каждые 4 цикла; обновите вкладку браузера.", wraplength=500).pack(anchor="w", pady=8)
    if state_path.exists():
        try:
            saved = genesis.load(state_path)
            identity.set("Экземпляр: " + saved["identity"])
            age.set("Цикл: " + str(saved["age"]))
        except Exception as exc:
            status.set("Не удалось прочитать состояние: " + str(exc))
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(100, poll)
    root.mainloop()


if __name__ == "__main__":
    main()
