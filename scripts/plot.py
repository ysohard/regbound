"""画图入口。"""

import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="DBConformer plot entry")
    parser.add_argument("--input", type=str, default="results/tables")
    parser.add_argument("--output", type=str, default="results/figures")
    return parser.parse_args()


def main():
    parse_args()
    # TODO: 在此调用 src 中的绘图流程函数，例如 src.plot()


if __name__ == "__main__":
    main()
