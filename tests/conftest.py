import os
import sys
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp(prefix="crypto-ai-test-")
os.environ["STATE_DIR"] = str(Path(_tmp) / "state")
os.environ["DATA_DIR"] = str(Path(_tmp) / "data")
os.environ.pop("TELEGRAM_BOT_TOKEN", None)
os.environ.pop("TELEGRAM_CHAT_ID", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
