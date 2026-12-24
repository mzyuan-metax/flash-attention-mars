# PORT-HISTORY — flash-attention-mars 版本移植记录

> 上游：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（BSD-3-Clause）。
> GPU 泛称 Mars GPU；架构编号 `htcore1000`/`htcore1500` 为编译目标技术口径。

## 版本移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-19 | FlashAttention-2 2.6.3（含源线命名适配） | 3.10.2.6 | 边界感知命名迁移（编译器宏/架构名/头目录/hctlass/flash C-API 类型）+ cu-bridge 构建链 + 预生成 442 kernel（fwd/bwd，htcore1000/1500）+ 4 子包适配 | 预生成 kernel 静态链接，免运行时 JIT | 全量 442 kernel 编译通过、wheel 产出；fwd/bwd/fp16/bf16 对拍通过；4 子包冒烟 50/50 | `main` + tag `v2.6.3`（5 wheel 附件） |
| 2026-12-22 | 2.6.3 | 3.10.2.6 | 反向缺陷修复：`flash_launch_parameter.cpp` 的 balance-grid override 加 `&& params.is_causal` | — | 同谱系 A/B：未修复 7/12 → 修复后 **12/12 PASS** | `main`（`d7058cf`） |
| 2026-12-23 | 评估 2.7.4.post1 / 2.8.3 | 3.10.2.6 | 构建 2.8.3 验证并做升级评估：Mars 实际执行的 htcore kernel 与 2.6.3 逐字节一致 | 结论：升级无收益且 d=64 causal s=16384 −17% → 维持 2.6.3 | 12/12 PASS（修复版） | `main` |
| 2026-12-24 | 2.6.3 | 3.10.2.6 | host dispatch 调优层：前向 `fwd_cfg_selector`/`fwd_cfg_table`、反向 `bwd_cfg_selector`、per-shape 表、grid 默认 `block_type=4` | 前向 d=128 峰值 102.3→140.9（+38%）、d=64 93.9→110.8（+18%）；fwdbwd d=128 最高 +36%；grid 均值 +9.3% | 24 形状点扫描对拍 ≤1.3e-3；g4 下 24/24 PASS；反向 12/12 PASS | `main`（`cd768b0`、`bd714d7`、`6635ae6`、`9d249f8`） |
| 2026-12-24 | 2.6.3 | 3.10.2.6 | 按最新规范重整 `mars/` 目录与英文 README（10 节），发布五实现对比报告与图表 | 汇总台账入 `mars/PERF.md` | 文档与目录重组（代码不变） | `main` |

## 转支持记录（§5A「初判不支持 → 转支持」）

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| 无（反向 s=8192/d=128/non-causal 缺陷属**已支持算子的正确性 bug 修复**，非能力不支持翻转；fp8 等为持续不支持项） | — | — | — | — | — | — |

## 反哺去向（§0.10 技能反哺追溯）

| 类别 | 目标技能 | 经验摘要 | 日期 |
|---|---|---|---|
| ① 项目技能 | `mars-hpcc-flash-attention` | host dispatch 调优方法（config selector + per-shape 表 + grid `block_type=4` + 反向 cfg1）、+38%/+18%/fwdbwd 收益、split-KV selector 不可做（全 config ATU trap） | 2026-12-24 |
| ② Mars 平台技能 | `mars-hpcc-gpu-specs` | host dispatch 选优与 grid 维度顺序调优的通用模式（纯 host 改动、env 可回退）；grid 粗扫易误判须多点重复测量 | 2026-12-24 |

> 注：本会话沙箱对 `~/.dsh/skills/` 与资产库 `mars-hpcc-agents` 为只读，技能更新草稿已备好
> 已于技能可写开放后正式双写同步：项目技能 `mars-hpcc-flash-attention` 与平台技能 `mars-hpcc-gpu-specs`（优化指南 §14）已更新，
> 并同步至 `~/.dsh/skills/` 与资产库 `mars-hpcc-agents`（提交 `6a52c09`、`637f7f6` 及 CHANGELOG 登记）。
