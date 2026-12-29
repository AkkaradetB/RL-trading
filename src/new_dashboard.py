"""Build new_dashboard.html from results/model_history.json and the page in src/new_dashboard_page.html.

    python -m src.new_dashboard
"""
from __future__ import annotations

import os


def build_new_dashboard(results_dir: str, path: str) -> str:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "new_dashboard_page.html"), encoding="utf-8") as f:
        page = f.read()
    with open(os.path.join(results_dir, "model_history.json"), encoding="utf-8") as f:
        data = f.read().replace("</", "<\\/")
    if page.count("__DATA__") != 1:
        raise ValueError("new_dashboard_page.html must contain __DATA__ once")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page.replace("__DATA__", data))
    return path


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(build_new_dashboard(os.path.join(root, "results"), os.path.join(root, "new_dashboard.html")))
