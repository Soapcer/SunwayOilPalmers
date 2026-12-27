"""Run this file in PyCharm to start the local story."""
from pathlib import Path
import os
import sys

if __name__ == "__main__":
    app = Path(__file__).resolve().with_name("Group6_SunwayOilPalmers_FinalProjectApp.py")
    os.chdir(app.parent)
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(app), "--server.address=127.0.0.1"]
    raise SystemExit(cli.main())
