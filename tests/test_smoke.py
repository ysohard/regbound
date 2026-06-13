"""最小冒烟测试，确保项目包可导入。"""


def test_import_src():
    import src

    assert src is not None
