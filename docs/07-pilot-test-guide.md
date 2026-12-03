# EDCA v1.0 真实数据试点测试手册

## 1. 试点目标

试点不是立即替换 DM3 或供应商平台，而是验证四个问题：

1. 公司合法拿到的数据能否通过 Reader/Profile 稳定进入统一 Schema；
2. 确定性质检能否降低无效视频进入人工标注的比例；
3. Agent 预标注能否减少人工从零观看和填写语义标签的工作；
4. 输出能否在不伪造控制语义的前提下进入公司的数据交付或训练准备流程。

## 2. 数据与合规前提

- 只使用公司明确授权导出的数据；
- 不抓包、不逆向 App、不绕过 DM3 权限；
- 试点数据不得提交到 Git 仓库；
- 若调用云端 VLM，先确认视频是否允许离开公司环境；
- 不允许云端时使用本地视觉模型；
- Reviewer 和数据用途应写入试点记录；
- 人脸、工位、客户物品等敏感内容按公司规定处理。

## 3. 建议样本

第一轮建议 20～50 个 Episode，而不是直接上 TB 规模：

- 10～20 个正常三视角任务；
- 5～10 个真实质量异常；
- 5～10 个失败、遮挡或难判断任务；
- 如有权限，加入一小批带 state/action/timestamp 的机器人数据；
- 尽量覆盖抓取、放置、整理等不同任务；
- 明确保留设备、任务、采集批次和来源。

## 4. 接入步骤

### 4.1 先检查合法导出结构

记录：

- Episode 目录边界；
- 视频数量、文件名、编码、FPS；
- task 元数据位置；
- 是否有设备时间戳；
- 是否有 state/action/pose；
- 单位、坐标系和 robot_type；
- 数据是否可完整导出。

如果只是 MP4 + 任务 JSON，先复制 Generic Profile 并修改字段映射。没有正式 DM3 字段文档时，不应把 Profile 命名为“官方 DM3 Adapter”。

### 4.2 Profile 契约测试

每个新 Profile 至少固定 2～3 个脱敏 Fixture，检查：

- 必需流；
- 相机角色；
- 任务字段；
- Episode 数量；
- 未映射字段策略；
- 单位与坐标元数据；
- 源文件不存在时的行为。

### 4.3 执行流水线

```bash
edca inspect <source> --profile <profile>
edca import <source> --profile <profile> --output <ingest>
edca qc <ingest>/dataset_manifest.json --output <qc>
edca curate <qc>/curated_manifest.json --provider ollama \
  --model <vision-model> --engine langgraph --output <agent>
edca review-ui <agent>/agent_manifest.json --output <review>
edca export-bundle <review>/reviewed_manifest.json --output <bundle>
```

每一步使用不同输出目录，保留上一阶段结果。

## 5. 人工金标

真实效果评测需要与 Agent 输出独立的人工金标：

- 金标人员不先看模型答案；
- 至少定义 outcome、objects、phases 和时间边界；
- 难例允许标记 uncertain；
- 对分歧样例进行二次仲裁；
- 记录标注耗时；
- 金标版本和标签定义必须固定。

不要使用 Replay Provider 的构造答案作为真实金标。

## 6. 建议指标

### 6.1 接入

- Episode 识别成功率；
- 必需字段保真率；
- Profile 未映射字段率；
- 原文件 SHA-256 一致率。

### 6.2 质检

- 每类异常 Precision/Recall；
- 正常 Episode 误阻断率；
- 单 Episode 处理耗时；
- 规则触发后的人工认可率。

### 6.3 Agent

- 路由正确率；
- 结构化输出有效率；
- VLM 重试率；
- 工具失败率；
- outcome accuracy；
- object F1；
- phase F1；
- temporal IoU；
- 跨视角冲突召回率。

### 6.4 人机协作

- 人工修改率；
- 平均字段修改数；
- 从零标注耗时；
- 预标注复核耗时；
- 相对节省时间；
- approve/reject/reanalyze 比例。

### 6.5 导出

- EDCA Bundle 成功率；
- LeRobot Eligibility 拒绝原因分布；
- 合格 LeRobot 回读成功率；
- 导出后再次 QC 通过率。

## 7. 第一轮建议通过条件

下面是试点建议，不是行业标准：

- 数据接入无静默丢字段；
- 原始文件 100% 不被修改；
- 所有 QC 阻断都有指标和证据；
- 损坏数据不调用 VLM；
- 模型非法输出不会导致未捕获异常；
- 所有 approved 标签都有 reviewer 和 Diff；
- 纯视频数据 100% 拒绝伪造 action/state；
- LeRobot 输出可以由 Reader 回读；
- 人工复核耗时相对从零标注有可测量下降；
- 所有报告数字可以从保存的 Artifact 复算。

语义准确率阈值应由业务用途决定，不应在看数据前随意规定。

## 8. 试点反馈如何转成迭代

只接受可以对应到真实证据的改进：

| 试点发现 | 优先改进 |
| --- | --- |
| 某供应商目录不同 | 新增/修改 Profile 契约 |
| 某批相机常误报模糊 | 校准该数据集规则版本 |
| 短动作被均匀抽样漏掉 | 增加运动触发的密集采样 |
| VLM 经常混淆阶段 | 修改标签本体、Prompt 或模型 |
| 人工主要改时间边界 | 增强边界细化工具 |
| Reviewer 需要更方便的时间线 | 引入成熟播放器/Rerun，而非重做整个平台 |
| 单机处理速度不足 | 先测瓶颈，再增加任务队列或并行 |
| 需要多人权限 | 再引入数据库、账号和审计服务 |

这能保证后续每一项技术都来自业务需求，而不是为了简历堆栈。

## 9. 简历和面试口径

真实、稳妥的表述：

> 基于负责人提出的跨供应商具身数据治理需求，设计并实现多源数据接入、确定性质检、多模态 Agent 预标注、人工复核和能力约束导出的 PoC；使用合成与公开格式完成端到端验证，并为授权真实数据试点建立评测流程。

只有在完成真实试点之后，才能补充：

- 实际供应商/Profile 数；
- 实际 Episode/数据量；
- QC Precision/Recall；
- 语义准确率和 temporal IoU；
- 人工时间节省；
- 实际被团队采用的范围。
