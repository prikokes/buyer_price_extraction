from datetime import datetime
from pathlib import Path
import os
import re
import sys
import threading

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class LogStream:
    def __init__(self,terminal,file,lock):
        self.terminal,self.file,self.lock = terminal,file,lock

    def write(self,text):
        with self.lock:
            self.terminal.write(text)
            if not self.file.closed:
                self.file.write(ANSI.sub("",text).replace("\r","\n"))
        return len(text)

    def flush(self):
        with self.lock:
            self.terminal.flush()
            if not self.file.closed:
                self.file.flush()

    def __getattr__(self,name):
        return getattr(self.terminal,name)


def setup_console_logging(directory):
    if getattr(sys,"_price_pipeline_logging",False):
        return
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,"reconfigure"):
            stream.reconfigure(encoding="utf-8",errors="backslashreplace")
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    name = re.sub(r"[^a-zA-Z0-9_-]","_",Path(sys.argv[0]).stem) or "python"
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_id = f"{name}_{stamp}_{os.getpid()}"
    os.environ["PRICE_PIPELINE_RUN_ID"] = run_id
    path = directory/f"{run_id}.console.log"
    file = path.open("a",encoding="utf-8",errors="backslashreplace",buffering=1)
    lock = threading.RLock()
    sys.stdout = LogStream(sys.stdout,file,lock)
    sys.stderr = LogStream(sys.stderr,file,lock)
    sys._price_pipeline_logging = True
    print(f"Log: {path}",flush=True)
