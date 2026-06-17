# CLAUDE.md (DBConformer)

本文件是本项目的执行规范。

## 适用范围
- 对本仓库 `DBConformer` 的所有代码修改、运行和实验管理生效。
- 任何命令、实验、调试与模型训练均按以下规则执行。

## 代码基本约定（严格遵守）

### 1. Clarify Before Coding
- State assumptions explicitly; if uncertain, ask rather than guess.
- When the request is ambiguous, present multiple interpretations instead of silently picking one.
- A brief planning exchange should precede any non-trivial implementation.

### 2. Simplicity First
- Do not over-engineer. No error handling for scenarios that can't happen, no abstractions for single-use code, no "flexibility" nobody asked for.
- Test: would a senior engineer call this overcomplicated? If yes, simplify.

### 3. Surgical Changes
- Change only what was requested. No drive-by refactoring or "improving" adjacent code.
- Prefer minimal diffs, small commits, backward-compatible and rollback-safe edits.

### 4. Goal-Driven Execution
- Transform imperative instructions into declarative goals with verification loops.
- Define precise inputs, outputs, and failure modes up front.
- Define verifiable success criteria and representative tests before starting — define "done" before building.

## 远端服务器运行指引（必读）
> 所有代码运行都在远端服务器上执行，包含 smoke 测试、训练、推理、评估。

- 在本地触发前，先连接服务器：
  - `ssh ubuntu@10.204.102.53`
- 服务器登录信息（按顺序单独一行保存）：
  - `用户: ubuntu`
  - `IP: 10.204.102.53`
  - `密码: kk12345678`

- 规则：
  - 不允许在本地直接运行项目脚本。
  - 每次运行命令前先确认当前会话在目标服务器内。
  - 新环境/依赖变更通过远端环境管理（如 conda/venv）进行。

## 运行与修改前置要求
- 每次运行项目、执行 smoke、修改任何代码前，都必须先阅读并遵循本文件。
- 任何执行结果、报错日志优先在远端定位后再给出结论。
- 在同一任务内保持命令与改动的最短链路，避免重复切换上下文。

## Git 管理方式
- 日常修改遵循 `feat/fix/chore/doc/refactor` 前缀。
  - 示例：`feat: add ...`
  - 示例：`fix: handle ...`
- 每次提交前保持变更聚焦，单一目的。
- 常用流程：
  1. `git pull --rebase`（同步最新主线）
  2. 修改并完成后 `git add` / `git commit`
  3. 推送到当前分支

## 备忘
- 本文件更新后，继续以此为准。
