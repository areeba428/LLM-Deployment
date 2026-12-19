"""Container entry point: start the Prometheus /metrics server, then Streamlit, in ONE process.

Why: app/streamlit_app.py also calls start_metrics_server(), but Streamlit only runs that script
when a browser session opens. Without this launcher, :9100/metrics did not exist until the first
visitor (and again after every pod restart), so Prometheus showed the app as down.
Streamlit executes the page script in this same process, so the metric objects in app.metrics
are shared, and the guarded second call in streamlit_app.py is a no-op.

    python -m app.run [streamlit options]      e.g. --server.port=8501 --server.address=0.0.0.0
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.config import get_settings
from app.metrics import start_metrics_server


def main() -> int:
    start_metrics_server(get_settings().metrics_port)
    from streamlit.web import cli as stcli  # imported late: heavy, and only needed here

    script = Path(__file__).with_name("streamlit_app.py")
    sys.argv = ["streamlit", "run", str(script), *sys.argv[1:]]
    return stcli.main()


if __name__ == "__main__":
    sys.exit(main())
