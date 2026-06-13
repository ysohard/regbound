"""数据加载与预处理相关工具。"""


def load_raw_data(*args, **kwargs):
    """Load raw data and return iterable data object."""
    raise NotImplementedError("请在此处实现原始数据读取逻辑")


def build_processed_data(*args, **kwargs):
    """Build processed data and save to data/processed/."""
    raise NotImplementedError("请在此处实现数据处理逻辑")
