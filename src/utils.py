"""通用工具函数。"""


def ensure_dir(path):
    """Create directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)

