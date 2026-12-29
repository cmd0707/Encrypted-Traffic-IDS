# 阶段 D 交差清单

核对日期：2026-12-29。以下路径均相对仓库根目录 `D:/code/encrypted-traffic-malware-detection`。

本次仅新增本清单与 `logs/handover/` 日志；不修改源码、模型、切分、既有结果、Word 报告或 `.gitignore`，不安装依赖、不提交或推送。

## 路径对照

| 用途 | 路径 | 对应材料 |
| --- | --- | --- |
| 泄漏/指纹门禁 | `src/audit_gate.py` | `run_audit_gate`（第 239 行）、CLI（第 288 行）；审计结果位于 summary 的 `audit_gate` |
| 分层告警与默认演示 | `src/tiered_alerter.py` | `run_tiered_demo`（第 112 行）、main（第 272 行）；对应 81 维 summary |
| 实验报告 | `HIKARI2021_加密流量检测实验记录与瓶颈分析报告-v5.docx` | “五（收官）”阶段 D 与“七、本地文件与检查点存档清单”列出的两份源码、summary 路径均与实物一致 |
| 默认 81 维结果 | `data/tiered_ids_demo/summary.json` | 保留既有结果，含门禁、阈值、分流、299 条 Background 记录及历史指纹 |
| 严格注入终端日志 | `logs/handover/audit_gate_strict_originh.log` | 完整 stdout/stderr、命令、时间及退出码 2 |
| 默认入口终端日志 | `logs/handover/tiered_alerter_default_81.log` | 已有 summary 的防覆盖提示及退出码 2；未重新训练 |
| 运行前核对 | `logs/handover/preflight_verification.json` | 报告清单证据、summary 元数据、原 55 / 运行时 57 文件基准及本次开始时指纹 |
| 最终核对 | `logs/handover/final_verification.json` | 命令结果、最终 SHA-256、缺失例外与本次新增文件清单 |

## 已执行命令

在仓库根目录按下列顺序执行；使用 ids_env，`-B` 禁止写入 Python 字节码缓存。

```bash
"D:/miniconda3/envs/ids_env/python.exe" -B -u -m src.audit_gate --strict --features originh
"D:/miniconda3/envs/ids_env/python.exe" -B -u -m src.tiered_alerter
```

- 严格门禁：输出 `FAIL` 和命中列 `originh`，实际退出码 **2**，符合拦截预期。
- 默认入口：默认 81 维；运行前已核对现有 summary，输出 `will not be overwritten`，实际退出码 **2**。这是防覆盖验证，不是本次演示成功重跑；未重新生成结果或重拟合 HGB。

## summary 文件核对

- 相对路径：`data/tiered_ids_demo/summary.json`。
- 文件大小：**258,120 bytes**。
- SHA-256：`6172c45a0dce585cd3cc53e67c4774d3b6e790c200a499746ceef024143889b1`。
- 路径与 v5 报告清单一致；大小和 SHA-256 与此前交付记录一致，运行后不变。v5 报告未显式列出此 JSON 的大小或完整 SHA-256，不能声称这两项来自 Word 报告。
- 既有结果：审计 `WARN`；三档数量为 NORMAL **91,904**、Tier 2 **12,016**、Tier 1 **1,031**，原 299 条 Background 全部命中 Tier 1。

## 完整性与交差状态

- [x] 两条目标命令依次执行，终端输出与退出码已落盘。
- [x] summary 路径、大小、SHA-256 及报告路径清单已核对。
- [x] 原 55 文件清单中，**54 个现存文件全部 SHA-256 匹配，0 个现存文件内容变化**。
- [x] summary 内运行时 57 文件清单中，**56 个现存文件全部匹配，0 个现存文件内容变化**。
- [x] 本次开始时现存文件运行前后不变；源码、模型、split_indices.npz、.gitignore 与报告均未修改。
- [ ] 不能宣称原 55 / 运行时 57 文件当前全部齐全：`HIKARI2021_加密流量检测实验记录与瓶颈分析报告-v4.docx` 在本次开始时已缺失。当前 v5 不是该文件的 SHA-256 替代证据；本次不恢复、不删除或改写报告。

原 55 文件核对来源：`C:/Users/MINGDA/AppData/Local/Temp/tiered-ids-before-gim81vrk.json`；完整基准已复制进运行前核对 JSON，便于随交差材料留存。历史阶段 C 的 v2/v3 Word 缺失记录另见既有 summary，不计入本次原 55 文件缺失数。

日志不强制入库；未更改任何忽略规则。高分告警仍需上下文复核，不能视为独立攻击判决。
