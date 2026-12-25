# UPSTREAM-TRACK — flash-attention-mars 上游同步追踪

> 上游：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-19 | FlashAttention-2 2.6.3 基线 | 首次移植基线（命名迁移 + 预生成 442 kernel + 4 子包） | 编译/加载/fwd/bwd/子包真卡全过 | `main` + tag `v2.6.3` |
| 2026-12-19 | 源线 `2.25.2` 分支名存档 | 保留源线历史分支（内部版本仍为 2.6.3） | 版本线存档，不单独演进 | `2.25.2` |
| 2026-12-23 | `2.7.4.post1` / `2.8.3` | 评估升级（构建 + 真卡对比）：Mars 实际运行的 htcore kernel 与 2.6.3 逐字节一致，公开 Python API 亦一致；差异均在 Mars 不运行的 SM80 CUTLASS 层 | 2.8.3 无性能收益，且 d=64 causal s=16384 实测回退 −17%；若升级须带上本仓 `d7058cf` 的 host balance 修复 | 维持 `main` = 2.6.3 |

## 同步策略

- **main**：当前版本线 2.6.3 + Mars 适配与 dispatch 性能优化（增量提交，Conventional Commits）。
- **版本分支**：`2.25.2` 为既有存档分支，不回填新优化；按规范不自动移植新 tag 分支，
  仅在用户明确指定目标 tag 时新建。
- **升级原则**：先验证 Mars 实际执行的 htcore kernel 源码是否变化；若仅 SM80/Hopper 层变化，
  默认不升级（无性能收益，反可能引入未适配代码）。
