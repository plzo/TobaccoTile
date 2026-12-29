"""Build self-contained Windows releases into local-only, never the project root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from app_info import VERSION


def locate_nsis():
    candidates = [os.environ.get("NSIS_EXE"), shutil.which("makensis"),
                  r"C:\Program Files\NSIS\makensis.exe",
                  r"C:\Program Files (x86)\NSIS\makensis.exe"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise SystemExit("未找到 NSIS。请安装 NSIS 3，或设置 NSIS_EXE 为 makensis.exe 路径。")


def run(command):
    print("Running:", subprocess.list2cmdline([str(x) for x in command]), flush=True)
    subprocess.run([str(x) for x in command], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["portable", "installer"])
    args = parser.parse_args()
    compiler = locate_nsis()
    release = ROOT / "local-only" / "releases" / VERSION
    stage = ROOT / "local-only" / "build" / args.mode
    release.mkdir(parents=True, exist_ok=True)
    stage.mkdir(parents=True, exist_ok=True)
    icon = ROOT / "assets" / "app.ico"
    if not icon.exists():
        from create_icon import create_icon
        create_icon(icon)
    dist = stage / "dist"
    command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
               "--onedir", "--windowed", "--name", "CropTobacco", "--noupx",
               "--distpath", dist, "--workpath", stage / "work", "--specpath", stage,
               "--paths", ROOT / "src", "--icon", icon,
               "--add-data", f"{icon}{os.pathsep}assets",
               "--exclude-module", "PyQt5", "--exclude-module", "PyQt6",
               "--exclude-module", "PySide6", "--exclude-module", "matplotlib",
               "--exclude-module", "scipy", "--exclude-module", "pandas",
               "--exclude-module", "IPython", "--exclude-module", "pytest",
               "--exclude-module", "yaml",
               ROOT / "run.py"]
    run(command)
    payload = dist / "CropTobacco"
    usage = (ROOT / "README.md").read_text(encoding="utf-8")
    usage = usage.replace("(docs/release-notes.md)", "(发布说明.md)")
    (payload / "使用说明.md").write_text(usage, encoding="utf-8")
    shutil.copy2(ROOT / "docs" / "release-notes.md", payload / "发布说明.md")
    # Run an actual frozen import/processing check, not the source interpreter.
    smoke = stage / "frozen-check"
    run([payload / "CropTobacco.exe", "--self-test", smoke])
    result = json.loads((smoke / "result.json").read_text(encoding="utf-8"))
    if not result.get("ok"):
        raise SystemExit(f"冻结程序自检失败: {result}")
    mode = "portable" if args.mode == "portable" else "installed"
    suffix = "Portable-Setup" if args.mode == "portable" else "Setup"
    output = release / f"CropTobacco-{VERSION}-win-x64-{suffix}.exe"
    # NSIS treats /D as an option on Windows; subprocess avoids Git Bash path conversion.
    run([compiler, "/INPUTCHARSET", "UTF8", f"/DVERSION={VERSION}", f"/DMODE={mode}", f"/DPAYLOAD={payload}",
         f"/DICON={icon}", f"/DOUTPUT={output}", ROOT / "packaging" / "windows.nsi"])
    if args.mode == "portable":
        archive = release / f"CropTobacco-{VERSION}-win-x64-Portable.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as package:
            for path in sorted(payload.rglob("*")):
                if path.is_file():
                    package.write(path, Path("CropTobacco") / path.relative_to(payload))
    hashes = []
    for path in sorted(release.iterdir()):
        if path.suffix in {".zip", ".exe"}:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            hashes.append(f"{digest}  {path.name}")
    (release / "SHA256SUMS.txt").write_text("\n".join(hashes) + "\n", encoding="utf-8")
    print(f"发布完成：{release}")


if __name__ == "__main__":
    main()
