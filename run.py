"""Application entry point for source execution and frozen Windows releases."""
from pathlib import Path
import json
import os
import sys
import traceback

ROOT = Path(__file__).resolve().parent
if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(ROOT / "src"))


def self_test(destination):
    """Offline packaging check using synthetic images, never customer data."""
    import tempfile
    import cv2
    import numpy as np
    import label_pb2
    from crop_engine import CropEngine, cv_imwrite
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="CropTobacco-check-") as temp:
        root = Path(temp)
        background = root / "背景"
        background.mkdir()
        cv_imwrite(background / "sample.png", np.full((120, 80, 3), 160, dtype=np.uint8))
        counts = {}
        for mode in ("crop", "full"):
            for label_format in ("segment", "detection"):
                output = root / f"{mode}-{label_format}"
                CropEngine(str(background), "", str(output), crop_height=60, overlap=30,
                           output_mode=mode, label_format=label_format, callback=lambda _: None).crop()
                images = sorted((output / "source").glob("*.png"))
                labels = sorted((output / "label").glob("*.aqlabel"))
                expected = 3 if mode == "crop" else 1
                assert len(images) == len(labels) == expected
                for image_path, label_path in zip(images, labels):
                    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), -1)
                    label = label_pb2.Label()
                    label.ParseFromString(label_path.read_bytes())
                    assert image.shape[:2] == (label.img_size.height, label.img_size.width)
                    assert label.dataset_type == getattr(label_pb2.Label.DataSetType,
                                                         "Segment" if label_format == "segment" else "Detection")
                counts[f"{mode}-{label_format}"] = expected
        import tkinter as tk
        root_window = tk.Tk()
        root_window.withdraw()
        root_window.update()
        root_window.destroy()
    (destination / "result.json").write_text(json.dumps({"ok": True, "counts": counts}), encoding="utf-8")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        self_test(sys.argv[2])
        return
    from crop_gui import main as gui_main
    gui_main()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    try:
        main()
    except Exception:
        details = traceback.format_exc()
        logs = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "CropTobacco" / "logs"
        try:
            logs.mkdir(parents=True, exist_ok=True)
            (logs / "error.log").write_text(details, encoding="utf-8")
        except OSError:
            pass
        if "--self-test" not in sys.argv:
            try:
                from tkinter import messagebox
                messagebox.showerror("CropTobacco 启动失败", f"无法启动软件。诊断信息：\n{logs / 'error.log'}")
            except Exception:
                pass
        sys.exit(1)
