"""Run this file in PyCharm to start the local story."""
from pathlib import Path
import sys
from streamlit.web import cli

if __name__ == "__main__":
    app = Path(__file__).with_name("Group6_SunwayOilPalmers_FinalProjectApp.py")
    sys.argv = ["streamlit", "run", str(app), "--server.address=127.0.0.1"]
    raise SystemExit(cli.main())
