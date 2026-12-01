"""
Запуск дашборда одной командой: проверяет requirements.txt, доустанавливает недостающее и стартует приложение.

    python run.py                          # демо-данные
    python run.py "Журнал_2026-10-28.csv"  # свой журнал (.csv или .zip)
    python run.py --no-browser             # не открывать браузер
"""
import importlib.metadata as md
import os
import re
import runpy
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = 8050


def missing_requirements():
    """Возвращает строки requirements, которые не установлены или не подходят по версии."""
    try:
        from packaging.requirements import Requirement
    except ImportError:  # packaging нет — проверяем только наличие пакета
        Requirement = None
    bad = []
    for line in (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        try:
            if Requirement:
                req = Requirement(line)
                ver = md.version(req.name)
                if req.specifier and not req.specifier.contains(ver, prereleases=True):
                    bad.append(line)
            else:
                md.version(re.split(r"[<>=!~\[; ]", line)[0])
        except md.PackageNotFoundError:
            bad.append(line)
    return bad


def ensure_requirements():
    bad = missing_requirements()
    if not bad:
        print("✔ Зависимости в порядке")
        return
    print("Устанавливаю недостающее:", ", ".join(bad))
    code = subprocess.call([sys.executable, "-m", "pip", "install", "-r", str(HERE / "requirements.txt")])
    if code != 0:
        sys.exit("✖ Не удалось установить зависимости (проверьте интернет/прокси или pip). "
                 f"Вручную: {sys.executable} -m pip install -r requirements.txt")


def open_when_ready(timeout=900):
    """Открывает браузер, когда сервер реально начал отвечать (журнал может читаться долго)."""
    import socket
    import time
    end = time.time() + timeout
    while time.time() < end:
        try:
            socket.create_connection(("127.0.0.1", PORT), timeout=1).close()
            webbrowser.open(f"http://127.0.0.1:{PORT}")
            return
        except OSError:
            time.sleep(1)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        journal = Path(args[0]).expanduser().resolve()
        if not journal.exists():
            sys.exit(f"✖ Файл не найден: {journal}")
        os.environ["JOURNAL_FILE"] = str(journal)

    ensure_requirements()
    os.chdir(HERE)
    sys.path.insert(0, str(HERE))
    if "--no-browser" not in sys.argv:
        threading.Thread(target=open_when_ready, daemon=True).start()
    print(f"Запуск… (чтение журнала может занять время) → http://127.0.0.1:{PORT}   Остановить: Ctrl+C")
    runpy.run_path(str(HERE / "app.py"), run_name="__main__")


if __name__ == "__main__":
    main()
