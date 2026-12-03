# EDCA

EDCA（Embodied Data Curation Agent）v1.3 是一个面向具身智能训练数据的轻量数据治理 PoC/MVP。它解决的是“不同供应商合法导出的数据如何进入公司自己的质检、证据自适应预标注、人工复核和交付流程”，并提供面向非技术同事的本机内部工作台；它不绕过供应商权限，也不会把任意视频伪造成机器人控制数据。

第一版四个阶段已经完成：

- `CanonicalEpisode` 领域模型；
- `FormatReader + DatasetProfile` 两层接入协议；
- Generic 多视角视频包 Reader；
- LeRobot v3 Reader；
- YAML Profile、来源追踪、SHA-256 和统一 Manifest；
- `detect / inspect / import / readers / profiles` CLI；
- 两类可运行演示数据和自动化测试；
- 基于 `ffprobe + PyAV + NumPy` 的完整解码与视觉质检；
- 多视角一致性和 LeRobot Parquet 信号完整性检查；
- 带规则版本、阈值、证据和建议的 `QualityReport`；
- C0 → C1 能力 Gate、合成异常集及 Precision/Recall 评测；
- LangGraph StateGraph 实现的多模态语义预标注 Agent，并保留 v1 原生状态机作为回归基线；
- LangChain 统一模型接入、图像消息和 Pydantic 结构化输出；
- 单/多视角、缺任务和 QC 阻断条件路由；
- 带时间戳关键帧、联系图和运动峰值边界复核；
- Ollama Vision 适配器、结构化输出重试和录制响应离线演示；
- 综合置信度、跨视角冲突识别、人工复核任务和完整运行轨迹。
- SQLite Checkpoint、逐 Episode thread、人工 interrupt/resume 和故障恢复基础；
- 正常样本一次全局 VLM、疑难样本按风险定向加证据的成本自适应策略；
- `sample_frames / sample_window / get_motion_peaks` 受控视频工具；
- LangGraph `Send` 多视角并行验证、确定性冲突消解和调用预算；
- 带错误类型、目标视角和时间区间的人工 reanalyze 反馈闭环；
- Agent 最终结果与工具轨迹、成本预算、Checkpoint 可恢复性双重评测；
- 本地 Review UI、字段级 Diff、批准/拒绝/重分析审计；
- 只有人工批准才能 C1 → C2；
- 自包含 EDCA Bundle 和能力约束的 LeRobot v3 保留式导出；
- 纯视频数据错误导出训练格式时的结构化拒绝；
- 语义评测接口和一键 v1 合成验收。

详细设计：

- [项目总览](docs/01-project-overview.md)
- [开源调研](docs/02-open-source-project-research.md)
- [阶段一开源采用决策](docs/adr/0001-open-source-adoption.md)
- [阶段一完成报告](docs/03-stage-1-report.md)
- [阶段二完成报告](docs/04-stage-2-report.md)
- [阶段三完成报告](docs/05-stage-3-report.md)
- [阶段四与 v1.0 交付报告](docs/06-stage-4-and-v1-delivery.md)
- [真实数据试点测试手册](docs/07-pilot-test-guide.md)
- [v1.1 全链路技术架构与运行手册](docs/08-v1.1-langchain-langgraph-architecture.md)
- [v1.2 证据自适应 Agent 全链路技术架构与运行手册](docs/09-v1.2-evidence-adaptive-agent.md)
- [v1.3 内部工作台产品与使用手册](docs/11-v1.3-internal-workbench.md)

## 快速开始

```bash
/opt/anaconda3/bin/python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python scripts/export_schemas.py
.venv/bin/python scripts/generate_demo_data.py
.venv/bin/python scripts/generate_qc_eval_data.py
```

### 面向非技术同事：启动完整内部工作台

```bash
.venv/bin/edca workbench \
  --workspace data/workbench \
  --inbox data/inbox \
  --host 127.0.0.1 \
  --port 8787
```

浏览器打开 `http://127.0.0.1:8787`。内置样例会直接出现在“新建批次”中；
真实授权数据先放入 `data/inbox/<批次目录>`，刷新后再选择。工作台覆盖：

```text
新建批次 → 格式/Profile 预检 → 导入与 QC → Agent 预标注
        → 三视角同步复核与结构化修改 → C2 批准 → ZIP 导出
```

工作台不要求普通标注员配置命令行。API Key 不在网页中保存，线上 Provider
仍通过服务进程的标准环境变量读取；真实数据也不会经浏览器重复上传。

检测与查看数据：

```bash
.venv/bin/edca readers
.venv/bin/edca profiles --directory configs/profiles

.venv/bin/edca detect samples/generic_multiview
.venv/bin/edca inspect samples/generic_multiview \
  --profile configs/profiles/generic_multiview.yaml
```

导入两类数据并生成统一 Manifest：

```bash
.venv/bin/edca import samples/generic_multiview \
  --profile configs/profiles/generic_multiview.yaml \
  --output outputs/generic

.venv/bin/edca import samples/lerobot_v3 \
  --profile configs/profiles/lerobot_standard_v3.yaml \
  --output outputs/lerobot
```

执行确定性质检：

```bash
.venv/bin/edca qc outputs/generic/dataset_manifest.json \
  --rules configs/quality_rules.yaml \
  --output outputs/generic_qc

.venv/bin/edca qc outputs/lerobot/dataset_manifest.json \
  --rules configs/quality_rules.yaml \
  --output outputs/lerobot_qc
```

`qc` 对阻断 Episode 返回退出码 `3`，并写出：

- `curated_manifest.json`：带 C0/C1 Gate 和报告引用的清单；
- `quality_reports/*.json`：逐 Episode 结构化结论；
- `evidence/`：只保存触发规则的证据帧；
- `quality_summary.json/.md`：机器和人工可读汇总。

评测已知的合成异常：

```bash
.venv/bin/python scripts/generate_qc_eval_data.py --force
.venv/bin/edca eval-qc \
  --suite configs/qc_eval_cases.yaml \
  --rules configs/quality_rules.yaml \
  --output outputs/qc_eval
```

运行语义预标注 Agent：

```bash
# 可复现的离线工作流演示；响应是明确标识的 fixture，不代表模型准确率
.venv/bin/edca curate outputs/generic_qc/curated_manifest.json \
  --provider replay \
  --responses configs/replay_vlm_responses.json \
  --config configs/agent.yaml \
  --output outputs/generic_agent

# 使用本机已经安装且支持图像输入的 Ollama 模型
.venv/bin/edca curate outputs/generic_qc/curated_manifest.json \
  --provider ollama \
  --model '<installed-vision-model>' \
  --engine langgraph \
  --config configs/agent.yaml \
  --output outputs/generic_agent_ollama

# 线上模型通过对应的 LangChain provider 包接入；API Key 使用供应商标准环境变量
.venv/bin/edca curate outputs/generic_qc/curated_manifest.json \
  --provider '<langchain-provider>' \
  --model '<vision-model>' \
  --structured-output-method json_schema \
  --engine langgraph \
  --output outputs/generic_agent_api
```

Agent 输出：

- `agent_manifest.json`：保留 C1，添加预标注/复核/运行轨迹引用；
- `episodes/*/evidence/`：按视角抽样的图片、联系图和证据清单；
- `episodes/*/adaptive_evidence/`：仅疑难视角/区间新增的证据及工具审计；
- `episodes/*/model/`：全局提案和逐视角验证的原始响应、错误与摘要；
- `episodes/*/preannotation.json`：VLM 结构化提案；
- `episodes/*/review_task.json`：复核优先级与原因；
- `episodes/*/agent_run.json`：逐步 decision/tool/input/output/next-state 轨迹；
- `agent_checkpoints.sqlite`：LangGraph 每步状态、人工中断和恢复点；
- `agent_summary.json/.md`：数据集汇总。

预标注不是 ground truth，阶段三不会自动把 Episode 升级到 C2。

人工复核：

```bash
# 启动仅监听本机的轻量复核页
.venv/bin/edca review-ui outputs/generic_agent/agent_manifest.json \
  --output outputs/generic_review \
  --host 127.0.0.1 \
  --port 8765

# 或直接通过 CLI 批准；省略 --annotation 时批准原提案
.venv/bin/edca review outputs/generic_agent/agent_manifest.json \
  generic_multiview__episode_0001 \
  --action approve \
  --reviewer '<reviewer>' \
  --output outputs/generic_review

# 发现某个阶段边界有误时，恢复原 LangGraph thread 做定向重分析
.venv/bin/edca review outputs/generic_agent/agent_manifest.json \
  generic_multiview__episode_0001 \
  --action reanalyze \
  --reviewer '<reviewer>' \
  --error-type phase_boundary \
  --target-view camera.right_hand.rgb \
  --start-seconds 1.20 \
  --end-seconds 1.80 \
  --provider ollama \
  --model '<installed-vision-model>' \
  --output outputs/generic_review
```

能力约束导出：

```bash
.venv/bin/edca export-bundle outputs/generic_review/reviewed_manifest.json \
  --output outputs/generic_bundle

# 只有原始数据确实具备视频、state、action、timestamp 和机器人元数据时允许
.venv/bin/edca export-lerobot outputs/lerobot_review/reviewed_manifest.json \
  --output outputs/lerobot_export
```

语义指标计算接口：

```bash
.venv/bin/edca eval-semantics \
  --suite configs/semantic_eval_cases.yaml \
  --output outputs/semantic_eval
```

仓库内的语义样例标记为 `fixture_only=true`，只验证指标实现，不能当成真实模型效果。

Agent 轨迹、成本与守卫评测：

```bash
.venv/bin/edca eval-agent outputs/generic_agent/agent_manifest.json \
  --config configs/agent.yaml \
  --output outputs/agent_trajectory_eval
```

一键运行完整合成闭环：

```bash
.venv/bin/python scripts/run_v1_demo.py --output outputs/v1_demo
```

它会执行导入、质检、LangGraph Agent、Fixture 审批与图恢复、EDCA Bundle、Generic→LeRobot 正确拒绝、LeRobot 导出回读、再次质检和 Agent 轨迹守卫评测，并生成 `v1_2_acceptance_report.json`。脚本名称保留 v1 历史兼容；v1.2 的自适应链路和 reanalyze 恢复另由自动化测试覆盖。

运行测试：

```bash
.venv/bin/pytest
```

当前基线：`32 passed`，Ruff 全部通过。

## 数据合规

- 不要把公司、客户或供应商原始数据提交到仓库；
- 不接入未授权的 DM3/RoboPocket 私有接口；
- `samples/` 只能存放公开、脱敏或脚本生成的数据；
- 纯视频数据可以完成统一管理和语义预标注，但没有可靠 action/state 时不能标记为策略训练就绪。

## 项目状态

v1.3 已达到“已知 Profile 下，非技术同事可通过浏览器完成单机内部批次”的试点标准。v1.2 的 Reader、Profile、Canonical Schema、QC、证据自适应 Agent、Review Gate 和能力约束导出保持不变；v1.3 在其上增加批次持久化、后台任务、同步视频工作台、结构化标签编辑、审核统计和压缩包下载。它仍不是生产平台：真实 DM3 Profile、真实 VLM 金标效果、内网统一登录、多人并发、存储规模和规则阈值需在试点后按证据迭代。
