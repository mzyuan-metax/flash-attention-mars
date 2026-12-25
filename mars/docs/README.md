# mars/docs — flash-attention-mars 项目文档索引

| 文档 | 内容 |
|---|---|
| [PORT-HISTORY.md](PORT-HISTORY.md) | 版本移植记录（日期/上游版本/SDK/适配改动/性能优化/验证结论/分支 tag）+ 转支持记录 + 技能反哺去向 |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | 已知问题与规避（现象→根因→规避→影响版本→是否上游缺陷→状态） |
| [PORT-DIFF.md](PORT-DIFF.md) | 相对上游差异清单（命名迁移、构建改动、host dispatch 调优、子包适配） |
| [UPSTREAM-TRACK.md](UPSTREAM-TRACK.md) | 上游 main/tag 追踪与取舍（含 2.7.4/2.8.3 升级评估） |

## 分工

- **覆盖率摘要（五类覆盖、四态清单）**：`../reports/`（`ops-coverage.md`、`api-coverage.md`）。
- **性能基准与优化台账**：`../PERF.md` + `../benchmarks/`。
- **详细构建/验证/运行步骤**：`../QUICK_START.md`；约束与踩坑：`../../AGENTS.md`。
- **环境快照**：`../ENV.md`。
