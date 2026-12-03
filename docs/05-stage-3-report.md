# 阶段三报告：多模态语义预标注 Agent

> 状态：Completed  
> 完成日期：2026-07-26  
> 阶段目标：在强制 C1 质量 Gate 之后，根据 Episode 上下文编排证据采样、VLM、边界复核、结构校验和人工复核任务

## 1. 阶段结论

阶段三已经形成可运行的 Agent 闭环：

```text
C1 Curated Manifest
  -> inspect_episode
  -> get_quality_report（强制，不允许模型跳过）
  -> route_episode
       ├── qc_blocked
       ├── task_recovery
       ├── single_view_semantic
       └── multi_view_semantic
  -> sample_evidence
  -> propose_task_semantics（VLM）
  -> refine_phase_boundaries
  -> validate_annotation
  -> create_review_task
  -> AgentRun + PreAnnotation + ReviewTask
```

这不是“一次多模态模型调用”。每个 Episode 都有显式状态、动态路线、多个结构化工具、失败重试、确定性护栏、运行检查点和逐步 Trace。

阶段三不会把模型提案当成 ground truth，也不会升级到 C2。C2 必须等待阶段四的人工批准或修正。

## 2. Agent 状态和路线

### 2.1 强制质量 Gate

Agent 首先读取 CanonicalEpisode 和 QualityReport：

- 只有 `C1_QUALITY_CHECKED` 且 QualityReport 未阻断，才能抽帧或调用 VLM；
- QC 阻断 Episode 进入 `qc_blocked`；
- 路由测试确认 QC 阻断时模型调用次数为 0；
- Agent 不能自行决定忽略视频损坏、必需视角缺失等确定性问题。

### 2.2 条件路由

| 条件 | 路线 | 后续行为 |
| --- | --- | --- |
| QC 未通过 | `qc_blocked` | 停止，不调用模型 |
| 任务文本缺失 | `task_recovery` | 生成候选任务，强制高优先级复核 |
| 一路视频 | `single_view_semantic` | 单视角语义标注 |
| 两路以上视频 | `multi_view_semantic` | 生成逐视角判断并检查冲突 |

路线由明确规则决定，大模型不能随意改写。

## 3. 结构化工具

当前 Agent 实际调用的工具：

| 工具 | 输入/输出 | 作用 |
| --- | --- | --- |
| `inspect_episode` | CanonicalEpisode → EpisodeInspection | 汇总能力、模态、任务和视角 |
| `get_quality_report` | URI → QualityReport | 执行 C1 强制 Gate |
| `route_episode` | Inspection → AgentRoute | 选择上下文处理路线 |
| `sample_evidence` | 视频流 → EvidenceBundle | 均匀抽帧、生成带时间戳联系图 |
| `propose_task_semantics` | Prompt + 图片 → SemanticAnnotation | VLM 生成语义提案 |
| `refine_phase_boundaries` | 视频 + Segments → Refinements | 在候选边界附近检查运动峰值 |
| `validate_annotation` | Proposal + Episode → Validation | 校验时间、视角、结构和冲突 |
| `create_review_task` | Validation → ReviewTask | 生成复核原因和优先级 |

所有主要工具输入输出都由 Pydantic 和 JSON Schema 约束，能够脱离工作流单独测试。

## 4. 证据采样与粗到细处理

### 4.1 粗采样

默认每个视角均匀抽取 6 帧：

- 保存帧号、时间戳、视角和局部运动强度；
- 为每个视角生成带时间标签的联系图；
- VLM 接收联系图，不直接吞入三路完整长视频；
- Evidence Manifest 记录所有图片 URI 和采样策略。

三视角演示产生 18 个证据帧和 3 张联系图；单视角 LeRobot 演示产生 6 个证据帧。

### 4.2 边界复核

VLM 给出粗粒度阶段后，系统在相邻阶段边界附近读取帧间灰度 MAD：

- 查找窗口内运动峰值；
- 只有峰值显著、时间有效且不破坏阶段顺序时才调整；
- 无足够证据时保留 VLM 原边界；
- 每个候选的原值、新值、运动分数和是否应用都写入 Trace。

这个算法是低成本 PoC，不被描述为精确动作分割模型。

## 5. 语义 Schema

首版 `SemanticAnnotation` 包含：

- 候选任务描述；
- 操作对象；
- `success / failure / uncertain`；
- 通用动作阶段；
- 阶段起止时间、自然语言描述和证据视角；
- 异常说明；
- 每个视角的独立结果判断；
- 模型自报置信度。

通用阶段限定为：

```text
idle
approach
contact_or_grasp
manipulate_or_transport
release
retract
recovery
failure
```

Schema 使用 `extra=forbid`。模型不能在输出中偷偷增加由视频猜测的 action、state、pose 或标定字段。

## 6. VLM 接入和诚实边界

### 6.1 Ollama Vision

已实现真实的 Ollama `/api/chat` 适配器：

- 将各视角联系图以 base64 图片输入；
- 将 `SemanticAnnotation.model_json_schema()` 作为结构化输出格式；
- 固定低 temperature；
- 记录 provider、model ID、prompt version、响应 SHA-256 和原始响应；
- 请求契约测试验证图片和 JSON Schema 均实际进入 Payload。

使用时需要本机已经安装一个支持图片输入的 Ollama 模型。

### 6.2 Replay Provider

仓库内的 `configs/replay_vlm_responses.json` 是录制/构造响应，只用于：

- 无模型和无网络环境下复现完整 Agent 工作流；
- 测试工具编排、Trace、Schema、重试和复核路由；
- 让项目 Demo 不依赖云端密钥。

它不代表 VLM 真实准确率。本机当前只有文本模型，没有安装视觉模型，因此本阶段端到端演示使用 Replay Provider；不能把其标签写成“模型识别正确”或报告语义准确率。

### 6.3 重试

模型输出会经过两层校验：

1. JSON/Pydantic Schema；
2. Episode 时长、阶段顺序、已知视角和时间越界规则。

失败后把具体错误作为 correction 再请求一次；仍失败则保留原始响应并创建 `MODEL_OUTPUT_FAILED` 高优先级复核任务。

## 7. 置信度和跨视角冲突

最终综合置信度不直接采用模型的 `overall_confidence`，而是组合：

```text
0.5 × 模型置信度
+ 0.2 × 结构有效性
+ 0.2 × 视角一致性
+ 0.1 × 质量状态
```

另外设置护栏：

- 源任务缺失时最高不超过 0.69；
- 跨视角结果冲突时最高不超过 0.49；
- 低于 0.75 创建 `LOW_COMPOSITE_CONFIDENCE`；
- 不同视角 outcome 不一致创建 `CROSS_VIEW_CONFLICT`；
- 当前 PoC 配置要求所有提案至少经过一次人工确认。

这些数值是版本化的 Agent Policy，不是统计校准后的概率。真实业务需要在阶段四用人工金标重新校准。

## 8. Trace 和检查点

`AgentRun` 对每一步记录：

- sequence；
- 当前 state；
- decision；
- tool；
- 输入/输出摘要；
- 成功、失败或跳过；
- 耗时和错误；
- 模型调用与响应追踪。

每次状态变化都会原子写入 `agent_run.checkpoint.json`。正常结束后写入最终 `agent_run.json` 并删除检查点。PoC 不引入 Redis、Kafka 或分布式调度。

## 9. 输出结构

```text
output/
├── agent_manifest.json
├── agent_summary.json
├── agent_summary.md
└── episodes/<episode_id>/
    ├── agent_run.json
    ├── preannotation.json
    ├── review_task.json
    ├── evidence/
    │   ├── evidence_manifest.json
    │   ├── contact_sheet_<view>.jpg
    │   └── <view>/coarse_*.png
    └── model/
        └── responses.json
```

原始媒体不被修改。Agent Manifest 保留 C1，并添加 SemanticAssessmentRef、AgentRun、Proposal 和 ReviewTask URI。

## 10. Golden 路由验收

`configs/agent_route_golden.yaml` 和自动化测试覆盖：

| Case | 验收结果 |
| --- | --- |
| 三视角、任务完整 | `multi_view_semantic` |
| 单视角 LeRobot | `single_view_semantic` |
| 必需视角缺失、QC blocked | `qc_blocked`，0 次 VLM |
| 源任务缺失 | `task_recovery`，高优先级复核 |
| 三视角 outcome 冲突 | 置信度封顶并创建冲突复核 |
| 首次响应非法 JSON | 自动重试一次并成功恢复 |

最终验收：

```text
24 automated tests passed
Ruff: All checks passed
Generic replay run: multi_view_semantic, 18 evidence frames
LeRobot replay run: single_view_semantic, 6 evidence frames
```

这里评估的是 Agent 路由和工程行为，不是视频语义准确率。

## 11. 为什么没有使用 LangGraph

阶段三采用约 8 个状态步骤的 Python 显式状态机，而没有引入 LangGraph：

- 当前状态图较小；
- 领域工具需要保持框架无关；
- 原子 JSON 检查点已满足 PoC 的可追踪性；
- 能直接展示路由、重试和失败处理逻辑；
- 避免仅为了简历关键词增加依赖。

如果后续需要跨进程恢复、长时间人工暂停或并行子图，可以保持工具协议不变，再迁移到 LangGraph。

## 12. 当前限制

- 尚未在真实手机采集视频上建立语义金标；
- 本机没有视觉 Ollama 模型，真实 VLM 端到端效果尚未测量；
- Replay 标签只用于工作流演示；
- 运动 MAD 只能辅助粗边界，不能替代动作分割模型；
- 联系图可能遗漏很短的关键动作；
- 多视角冲突依据结构化 outcome，不做跨视角几何一致性；
- 当前只有模型提案和 ReviewTask，人工编辑、批准和差异记录属于阶段四。

## 13. 项目进度

| 内容 | 状态 |
| --- | --- |
| 需求、方案、开源调研 | 完成 |
| 阶段一：数据底座与接入 | 完成 |
| 阶段二：质检与能力分级 | 完成 |
| 阶段三：预标注 Agent 与复核路由 | 完成 |
| 阶段四：人工复核、导出与最终评测 | 未开始 |

按完整项目工作量估算，当前约完成 **75%**。

## 14. 下一阶段

阶段四将完成：

- 轻量人工复核界面；
- 修改前后 Diff、批准、驳回和重新分析；
- 人工批准后 C1 → C2；
- EDCA Bundle 导出；
- 有 state/action/timestamp 且语义明确时的 LeRobot 条件导出；
- 对纯视频策略训练导出的正确拒绝；
- 路由、语义、人工修改率、复核耗时和导出能力的最终评测报告。
