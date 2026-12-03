# 阶段四与 v1.0 交付报告

> 状态：Completed  
> 完成日期：2026-07-26  
> 版本：EDCA v1.0.0  
> 结论：第一版 PoC/MVP 已形成可运行、可审计、可用授权数据进入试点的完整闭环

## 1. 最终闭环

```text
合法导出的供应商/公开数据
  -> Reader + Profile
  -> CanonicalEpisode (C0)
  -> 确定性质检 + 证据 (C1)
  -> Agent 路由 + VLM 预标注
  -> ReviewTask
  -> 人工修改 / 批准 / 拒绝 / 重分析
  -> 批准后 C2
  -> EDCA Bundle
  -> 条件满足时 LeRobot v3 保留式导出
  -> 回读、再次质检和评测报告
```

至此，项目已经不是几个互不相连的脚本，而是一个有能力 Gate、来源追踪、失败拒绝和人工责任边界的端到端系统。

## 2. 人工复核

### 2.1 Review UI

`edca review-ui` 使用 Python 标准库提供仅监听本机的轻量页面：

- 查看各视角带时间戳联系图；
- 查看 Agent 优先级与复核原因；
- 编辑完整 `SemanticAnnotation` JSON；
- 批准、拒绝或要求重新分析；
- 展示当前 Episode 状态。

页面只允许读取 AgentRun 已登记的联系图路径，不能通过 URL 任意读取本地文件。默认绑定 `127.0.0.1`，没有被包装成公网多人平台。

### 2.2 CLI 复核

同一服务也提供可测试的 CLI：

```bash
edca review <agent_manifest> <episode_id> \
  --action approve|reject|reanalyze \
  --reviewer <name> \
  --annotation <edited.json> \
  --output <workspace>
```

UI 和 CLI 共享 ReviewService，不存在两套审批逻辑。

### 2.3 Diff 与审计

审批不会覆盖模型原提案：

- Proposal 保持原文件不变；
- Approved Annotation 写入新文件；
- 嵌套对象和列表生成字段级 JSON Path Diff；
- ReviewRecord 保存 reviewer、action、comment、时间和修改；
- 每次操作生成独立记录；
- Reviewed Manifest 保存最新状态和记录 URI。

自动化测试实际修改 `task_description`，并验证 Diff 精确为 `$.task_description`。

## 3. C1 → C2 Gate

| 人工动作 | 能力等级 | `semantic_ready` | 结果 |
| --- | --- | --- | --- |
| approve，且最终 Schema/时间/视角校验通过 | C2 | pass | 可导出批准语义 |
| reject | C1 | blocked | 不能作为语义真值导出 |
| reanalyze | C1 | pending | 等待重新运行 Agent |

即使模型综合置信度很高，阶段三也不会自动授予 C2。只有带 reviewer 的 approve 记录才能升级。

C2 仍不是“机器人策略训练就绪”。`sensor_aligned` 和 `target_ready` 继续为 pending，缺口明确写为：

```text
sensor alignment, coordinate frames and action semantics are not validated
```

## 4. EDCA Bundle

任何人审批准的 C2 Episode 可以导出自包含 EDCA Bundle：

```text
bundle/
├── bundle_manifest.json
├── export_eligibility.json
└── episodes/<episode_id>/
    ├── manifest.json
    ├── annotation.json
    ├── quality_report.json
    ├── review_record.json
    ├── provenance.json
    └── streams/
```

特性：

- 拷贝并重写流 URI，交付包不依赖源目录；
- state/action/video 等重复源文件按 Episode 内 URI 去重；
- 对交付文件计算 SHA-256；
- 未批准 Episode 生成 Eligibility Report 并拒绝；
- 不修改原始文件。

EDCA Bundle 适合统一浏览、语义数据交付和后续转换，但不宣称所有 Bundle 都可以训练机器人策略。

## 5. LeRobot v3 条件导出

### 5.1 允许条件

每个 Episode 必须同时满足：

- 人工批准、达到 C2；
- 存在 RGB video、state、action、timestamp；
- source format 本身是 LeRobot v3；
- robot_type 已知；
- 原始信号文件仍然存在。

第一版只做“控制信号保留式导出”，不把普通视频猜成 action，也不把不同机器人动作空间强行映射。

### 5.2 输出

- 重建 LeRobot v3 `meta/info.json`；
- 写入 tasks 和 Episode Parquet；
- 按 Episode 切片并重编号信号 Parquet；
- 导出相应视频；
- 在 `meta/edca_annotations.jsonl` 保存批准的语义 Sidecar；
- 写入 Eligibility Report 和 Export Summary。

### 5.3 实际验收

Generic 三视角数据即使达到 C2，导出 LeRobot 仍以退出码 `5` 拒绝：

```text
missing action/state/timestamp
source is generic_media, not existing LeRobot control semantics
robot_type missing
```

合成 LeRobot 数据导出后：

```text
LeRobotV3Reader roundtrip: true
重新 import: 1 Episode
重新 QC: 1 passed / 0 blocked
```

这种“正确拒绝不成立的转换”是本项目最重要的业务真实性之一。

## 6. 语义评测接口

`edca eval-semantics` 支持：

- outcome accuracy；
- object Precision / Recall / F1；
- phase Precision / Recall / F1；
- 同标签阶段的 mean temporal IoU。

仓库自带两个人工编写的小样例，用于验证指标代码：

```text
fixture_only = true
cases = 2
outcome accuracy = 0.500
object F1 = 0.833
segment F1 = 1.000
mean temporal IoU = 0.839
```

这些数字故意不是包装过的“高分”，也不是实际 VLM 指标。真实模型效果必须换成独立人工标注的视频金标后再测。

## 7. 一键 v1 验收

```bash
.venv/bin/python scripts/run_v1_demo.py --output outputs/v1_demo
```

脚本只使用合成数据和 Replay Provider，自动执行：

1. Generic/LeRobot 导入；
2. 确定性质检；
3. Agent 预标注；
4. 明确标记的 Fixture 自动批准；
5. Generic EDCA Bundle；
6. Generic → LeRobot 正确拒绝；
7. LeRobot 导出；
8. LeRobot 回读与再次 QC；
9. Fixture 语义指标；
10. `v1_acceptance_report.json`。

最终报告：

```text
generic_bundle_created: true
generic_lerobot_correctly_rejected: true
lerobot_export_eligible: true
lerobot_roundtrip_valid: true
lerobot_roundtrip_qc_passed: true
all_acceptance_checks_passed: true
```

报告明确带有 `fixture_only=true` 和免责说明。

## 8. 工程验收

```text
EDCA version: 1.0.0
29 automated tests passed
Ruff: All checks passed
```

测试覆盖：

- Reader/Profile/Schema；
- 媒体和信号质检；
- QC Precision/Recall Fixture；
- Agent 五类路由和一次重试；
- Ollama Vision Payload；
- 证据联系图；
- approve/reject/reanalyze；
- 字段级 Diff 和 C2 Gate；
- EDCA Bundle 与 SHA-256；
- Generic → LeRobot 拒绝；
- LeRobot 导出回读；
- 语义指标计算。

## 9. “项目完成”应该如何理解

### 9.1 已经完成

v1.0 可以被描述为：

> 一个面向多源具身数据的可运行 PoC/MVP，完成数据接入、确定性质检、多模态 Agent 预标注、人工复核、能力分级、统一交付和有条件训练格式导出的完整闭环，可以接入授权的脱敏数据开展试点。

这就是第一版项目完成。

### 9.2 还不是生产平台

以下工作需要真实试点证据驱动，不能在当前阶段凭想象堆叠：

- DM3 正式导出 Profile/API；
- 其他商业供应商的授权样例；
- 真实视觉模型选择和提示词校准；
- 真实 QC/语义金标效果；
- 用户登录、权限、并发任务和对象存储；
- 大规模性能和成本；
- 多人复核一致性；
- 坐标、单位、标定和跨机器人动作映射。

因此，后续不是简单“随便修几个小问题”就能生产上线，而是：

> 第一版技术闭环完成；接下来根据真实试点需求做有证据的增量迭代。

## 10. 当前总进度

| 内容 | 状态 |
| --- | --- |
| 需求、方案、开源调研 | 完成 |
| 阶段一：数据底座与接入 | 完成 |
| 阶段二：质检与能力分级 | 完成 |
| 阶段三：预标注 Agent 与复核路由 | 完成 |
| 阶段四：人工复核、导出与最终评测 | 完成 |
| v1.0 合成验收 | 完成 |
| 授权真实数据试点 | 待开展 |

按既定第一版范围，开发进度为 **100%**。
