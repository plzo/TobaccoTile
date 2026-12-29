"""Responsive Tk desktop interface; all widget access stays on the UI thread."""
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from app_info import APP_NAME, APP_TITLE, VERSION
from crop_engine import CropEngine


class CropImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("780x790")
        self.root.minsize(720, 740)
        self.root.configure(bg="#f3f6f5")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        icon = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])) / "assets" / "app.ico"
        if icon.exists():
            self.root.iconbitmap(str(icon))
        style = ttk.Style(root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TFrame", background="#f3f6f5")
        style.configure("TLabel", background="#f3f6f5", foreground="#243d39", font=("Microsoft YaHei UI", 10))
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 21, "bold"), foreground="#164f43")
        style.configure("Muted.TLabel", foreground="#637872", font=("Microsoft YaHei UI", 9))
        style.configure("TButton", font=("Microsoft YaHei UI", 10), padding=(12, 7))
        style.configure("Accent.TButton", background="#206653", foreground="white")
        style.map("Accent.TButton", background=[("active", "#184d40"), ("disabled", "#8eaaa1")])
        self.bg_path = tk.StringVar()
        self.obj_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.output_mode = tk.StringVar(value="裁剪小图")
        self.label_format = tk.StringVar(value="segment（分割）")
        self.crop_height = tk.StringVar(value="60")
        self.overlap = tk.StringVar(value="30")
        self.repeat_time = tk.StringVar(value="1")
        self.edge_rate = tk.StringVar(value="0.2")
        self.paste_density = tk.StringVar(value="1.0")
        self.processing = False
        self.events = queue.Queue()
        self.cancel_event = threading.Event()
        self.fields = []
        self.setup_ui()
        self.root.after(60, self.poll_events)

    def setup_ui(self):
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        frame = ttk.Frame(self.root, padding=(28, 22))
        frame.grid(sticky="nsew")
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(13, weight=1)
        ttk.Label(frame, text=APP_NAME, style="Title.TLabel").grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(frame, text=f"图像裁剪与标注  /  v{VERSION}", style="Muted.TLabel").grid(row=1, column=0, columnspan=3, sticky="w", pady=(1, 18))
        for row, title, variable in [(2, "背景图像", self.bg_path), (3, "杂质素材（可选）", self.obj_path), (4, "输出目录", self.output_path)]:
            ttk.Label(frame, text=title).grid(row=row, column=0, sticky="w", padx=(0, 14), pady=7)
            entry = ttk.Entry(frame, textvariable=variable)
            entry.grid(row=row, column=1, sticky="ew", padx=(0, 8))
            button = ttk.Button(frame, text="选择…", command=lambda v=variable: self.choose(v))
            button.grid(row=row, column=2)
            self.fields.extend([(entry, "normal"), (button, "normal")])
        ttk.Label(frame, text="杂质留空时仅处理背景；输出的 source / label 必须为空。", style="Muted.TLabel").grid(row=5, column=0, columnspan=3, sticky="w", pady=(2, 13))
        for row, title, variable, values in [(6, "输出模式", self.output_mode, ["裁剪小图", "输出大图（粘贴后）"]),
                                             (7, "标注格式", self.label_format, ["segment（分割）", "detection（检测）"])]:
            ttk.Label(frame, text=title).grid(row=row, column=0, sticky="w", pady=6)
            combo = ttk.Combobox(frame, textvariable=variable, values=values, state="readonly")
            combo.grid(row=row, column=1, columnspan=2, sticky="ew")
            self.fields.append((combo, "readonly"))
        ttk.Separator(frame).grid(row=8, column=0, columnspan=3, sticky="ew", pady=15)
        params = ttk.Frame(frame)
        params.grid(row=9, column=0, columnspan=3, sticky="ew")
        params.columnconfigure(1, weight=1)
        params.columnconfigure(3, weight=1)
        specs = [("裁剪高度 / px", self.crop_height), ("重叠高度 / px", self.overlap),
                 ("重复次数", self.repeat_time), ("边缘粘贴比例", self.edge_rate),
                 ("杂质密度 / 每100px", self.paste_density)]
        for index, (title, variable) in enumerate(specs):
            row, column = divmod(index, 2)
            ttk.Label(params, text=title).grid(row=row, column=column*2, sticky="w", padx=(0 if column == 0 else 18, 8), pady=7)
            entry = ttk.Entry(params, textvariable=variable, width=12)
            entry.grid(row=row, column=column*2+1, sticky="ew")
            self.fields.append((entry, "normal"))
        ttk.Label(frame, text="整图模式不使用裁剪高度和重叠高度。采用顺序处理以保持输出编号稳定。", style="Muted.TLabel").grid(row=10, column=0, columnspan=3, sticky="w", pady=(8, 12))
        self.status = tk.StringVar(value="就绪 · 选择输入与输出目录后开始")
        ttk.Label(frame, textvariable=self.status).grid(row=11, column=0, columnspan=3, sticky="w")
        self.progress = ttk.Progressbar(frame, mode="indeterminate")
        self.progress.grid(row=12, column=0, columnspan=3, sticky="ew", pady=(8, 12))
        log_frame = ttk.Frame(frame)
        log_frame.grid(row=13, column=0, columnspan=3, sticky="nsew")
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.status_text = tk.Text(log_frame, height=8, wrap="word", font=("Microsoft YaHei UI", 9), bg="#ffffff", fg="#304c44", relief="flat", padx=12, pady=10, state="disabled")
        self.status_text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_frame, command=self.status_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.status_text.configure(yscrollcommand=scrollbar.set)
        buttons = ttk.Frame(frame)
        buttons.grid(row=14, column=0, columnspan=3, sticky="ew", pady=(16, 0))
        self.start_btn = ttk.Button(buttons, text="开始处理", style="Accent.TButton", command=self.start_crop)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(buttons, text="停止", state="disabled", command=self.stop_crop)
        self.stop_btn.pack(side="left", padx=10)
        ttk.Button(buttons, text="清空日志", command=self.clear_log).pack(side="right")

    def choose(self, variable):
        path = filedialog.askdirectory(parent=self.root, title="选择文件夹")
        if path:
            variable.set(path)

    def log(self, message):
        self.status_text.configure(state="normal")
        self.status_text.insert("end", message + "\n")
        if int(self.status_text.index("end-1c").split(".")[0]) > 1500:
            self.status_text.delete("1.0", "300.0")
        self.status_text.see("end")
        self.status_text.configure(state="disabled")

    def clear_log(self):
        self.status_text.configure(state="normal")
        self.status_text.delete("1.0", "end")
        self.status_text.configure(state="disabled")

    def parameters(self):
        bg = Path(self.bg_path.get().strip()).resolve()
        obj = self.obj_path.get().strip()
        output_text = self.output_path.get().strip()
        if not self.bg_path.get().strip() or not bg.is_dir():
            raise ValueError("请选择有效的背景图像目录。")
        if obj and not Path(obj).is_dir():
            raise ValueError("杂质素材目录不存在；不使用杂质时请清空该输入框。")
        if not output_text:
            raise ValueError("请选择输出目录。")
        output = Path(output_text).resolve()
        for source in [bg] + ([Path(obj).resolve()] if obj else []):
            if output == source or output in source.parents or source in output.parents:
                raise ValueError("输出目录不能与背景或杂质目录相同，也不能相互包含。")
        full = self.output_mode.get().startswith("输出大图")
        return dict(bg_path=str(bg), obj_path=obj, output_path=str(output),
                    crop_height=60 if full else int(self.crop_height.get()),
                    overlap=30 if full else int(self.overlap.get()),
                    repeat_time=int(self.repeat_time.get()), edge_rate=float(self.edge_rate.get()),
                    paste_density=float(self.paste_density.get()), output_mode="full" if full else "crop",
                    label_format="detection" if self.label_format.get().startswith("detection") else "segment")

    def start_crop(self):
        if self.processing:
            return
        try:
            params = self.parameters()
            self.cancel_event.clear()
            engine = CropEngine(**params, callback=lambda text: self.events.put(("log", text)), cancel_event=self.cancel_event)
        except (ValueError, TypeError) as exc:
            messagebox.showerror("请检查参数", str(exc), parent=self.root)
            return
        self.processing = True
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        for field, _ in self.fields:
            field.configure(state="disabled")
        self.status.set("正在处理…")
        self.progress.start(12)
        self.clear_log()
        threading.Thread(target=self.crop_worker, args=(engine,), daemon=True).start()

    def crop_worker(self, engine):
        try:
            completed = engine.crop()
            self.events.put(("done", completed))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def stop_crop(self):
        self.cancel_event.set()
        self.stop_btn.configure(state="disabled")
        self.status.set("正在停止 · 等待当前处理步骤结束…")

    def poll_events(self):
        for _ in range(150):
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self.log(value)
            else:
                self.processing = False
                self.progress.stop()
                self.start_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")
                for field, state in self.fields:
                    field.configure(state=state)
                if kind == "error":
                    self.status.set("处理失败 · 请查看日志")
                    self.log(f"错误：{value}")
                    messagebox.showerror("处理失败", value, parent=self.root)
                elif value:
                    self.status.set("处理完成")
                    self.log("处理完成。")
                else:
                    self.status.set("已停止 · 已写出的结果予以保留")
        self.root.after(60, self.poll_events)

    def close(self):
        if self.processing:
            if messagebox.askyesno("正在处理", "停止处理并退出？当前步骤可能尚未写完，建议停止后再退出。", parent=self.root):
                self.stop_crop()
            return
        self.root.destroy()


def main():
    root = tk.Tk()
    CropImageApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
