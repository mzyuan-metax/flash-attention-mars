# mars/ — flash-attention-mars 移植新增目录

> 移植项目新增的全部文件统一存放于此（上游源码树保持原始结构；规范见维护技能
> `mars-hpcc-github` §6A）。GPU 泛称 Mars GPU。本目录不含厂商标识/运维凭据；SDK 版本号与
> mars 版本标识允许出现在本目录（根 `README.md` 禁 SDK 版本号）。

## 目录用途

| 子目录/文件 | 用途 |
|---|---|
| `README.md`（本文件） | mars 目录总说明 + 维护技能 + 与根 README/AGENTS 的分工 |
| `QUICK_START.md` | 快速上手：详细编译、验证、运行与排错步骤（根 README 对应节只留代码块） |
| `ENV.md` | 离线真机环境快照（SDK/驱动/toolchain/环境变量/wheelhouse；无 IP/凭据） |
| `PERF.md` | 性能基准与平台特性性能优化台账（对照口径 + 实测绝对值 + 优化前后/回退条件） |
| `benchmarks/` | 性能基准脚本与原始结果数据（`data/`、`cross_raw/`） |
| `PROMPT.md` | 完整提示词（根 README「提示词」节内联精简版的完整版） |
| `DEPS.md` | 依赖清单单一事实源（依赖+精确版本+说明） |
| `docs/` | 项目文档：`README.md` 索引、`PORT-HISTORY.md`、`KNOWN-ISSUES.md`、`PORT-DIFF.md`、`UPSTREAM-TRACK.md` |
| `reports/` | 测试报告与五类覆盖清单（`ops-coverage.md`、`api-coverage.md`）及专项报告、`charts/` |
| `ops/` | 算子级测试报告与测试脚本入口（算子库项目专属目录） |
| `samples/` | Demo 案例（一案例一文件夹：可运行入口 + 运行结果 + 案例 README） |
| `tests/` | 可复现测试代码（`verify_grads.py`、`test_fa_subs.py` 等） |
| `scripts/` | `install_deps.sh`（离线感知依赖安装）等脚本 |

上游源树自带 README 保留在根目录 `README_MX.md`（未覆盖、未删除）。

## 维护技能（仅列名，技能不随仓推送）

- `mars-hpcc-github`：仓库/README/AGENTS/发布/测试报告/目录结构规范（总维护技能）。
- `mars-hpcc-audit`：红线审计策略、误报判定与审计 ledger（调用 `audit.sh` 引擎）。
- `mars-hpcc-offline-build`：离线真卡编译运行方法论。
- `mars-hpcc-flash-attention`：本仓维护技能（FA2 移植、442 kernel 预生成构建、4 子包）。
- `mars-hpcc-convert`：边界感知迁移 CLI 与本包迁移案例。
- `mars-hpcc-gpu-specs`：Mars GPU 规格、warp64 执行模型与 kernel 调优指南。

## 与根 README.md / AGENTS.md 的分工

- **根 `README.md`**：英文主入口（十节，编译/验证/运行三节只留可复制代码块）。
- **`AGENTS.md`**：约束、条件、过程描述（构建环境、踩坑、验证数据、已知限制）；
  仓内 mars 版本标识与 SDK 版本号的唯一载体。
- **本目录（`mars/`）**：快速上手指南、环境快照、性能台账、迁移台账文档、覆盖率清单、
  基准脚本与原始数据、Demo 案例与可复现测试代码。
