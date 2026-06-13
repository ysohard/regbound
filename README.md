# DBConformer

## 1. 项目目标

构建一个可复现的机器学习/深度学习实验项目模板，统一项目结构与执行方式，便于后续所有项目快速复用与协作。

## 2. 目录说明

| 目录/文件 | 职责 |
| --- | --- |
| `README.md` | 记录项目目标、安装步骤、运行方式、数据来源、目录职责。 |
| `data/` | 保存原始与中间数据；`data/raw/` 只读，`data/processed/` 存放清洗/中间结果。 |
| `src/` | 可复用核心代码（库式模块），如配置、数据处理、模型、通用工具函数。 |
| `scripts/` | 训练、评测、绘图、流水线脚本的入口（解析参数并调用 `src/`）。 |
| `results/` | 存放实验产物：图表、表格、日志摘要。 |
| `tests/` | 最小化可运行测试与持续性检查。 |

## 3. 安装步骤

```bash
# 1) 创建并激活虚拟环境（任选其一）
python -m venv .venv
source .venv/bin/activate

# 2) 安装依赖
pip install -r requirements.txt
```

> 依赖文件可使用 `requirements.txt`，也可根据项目改为 `environment.yml` 或 `pyproject.toml`。

## 4. 运行命令示例

```bash
# 训练
python scripts/train.py --experiment-name baseline

# 评测
python scripts/evaluate.py --experiment-name baseline

# 绘图
python scripts/plot.py --input results/tables --output results/figures

# 串联流程（可按需编辑参数）
bash scripts/run_pipeline.sh
```

## 5. 数据来源说明

请在本仓库外部或单独的数据存储中准备数据源，下载后仅放入 `data/raw/`。

- `data/raw/`：原始数据（只读）
- `data/processed/`：清洗/特征化后的中间数据
- 避免在仓库中提交敏感数据、个人隐私数据或未经授权的数据文件。

## 6. 约定说明（请遵守）

1. `src/` 作为库，`scripts/` 作为入口，`scripts/` 不应承载核心算法逻辑。
2. 所有路径统一定义在 `src/config.py`，避免在代码中硬编码绝对路径。
3. `data/raw/` 只读；处理输出都写入 `data/processed/`。
4. `results/` 下的输出按实验名称/日期分目录保存，避免覆盖。
5. `.gitignore` 包含大文件、密钥、缓存、虚拟环境、`data/raw/`、`data/processed/`、`results/logs/` 等。
