# 阶段二报告：确定性质检与能力 Gate

> 状态：Completed  
> 完成日期：2026-07-26  
> 阶段目标：对阶段一的 CanonicalEpisode 做可解释、可复现的媒体/信号质检，并严格执行 C0 → C1

## 1. 阶段结论

阶段二已经形成第二个可运行闭环：

```text
Dataset Manifest (C0)
  -> 加载版本化规则
  -> ffprobe 容器探测
  -> PyAV 完整解码和抽样视觉指标
  -> 多视角容器级一致性
  -> Parquet 信号与时间戳完整性
  -> QualityReport + 异常证据
  -> 无阻断问题：C1 / 有阻断问题：保持 C0
```

它解决的是“哪些 Episode 可继续进入语义预标注”，不是用一个模糊总分判断数据好坏。每条问题都包含规则编号、严重级别、指标、阈值、流名称、证据时间点/帧和处理建议。

## 2. 实现内容

### 2.1 媒体检查

- `ffprobe` 读取 codec、container、分辨率、FPS、时长和容器声明帧数；
- PyAV 从头到尾解码视频，不以“能打开第一帧”代替完整性检查；
- 检查无帧/解码失败、时长过短和声明/实际帧数不一致；
- 用 NumPy 计算近黑帧、过曝帧、Laplacian 清晰度和相邻帧 MAD；
- 只在规则触发时写出 PPM 证据帧，避免复制整份原始视频；
- 原始文件只读，质检前后的 SHA-256 回归测试保持一致。

### 2.2 多视角检查

统一 Schema 不要求固定三视角。只有存在两路以上视频时才执行：

- 最大时长差；
- 最大 FPS 差；
- 可配置的分辨率一致性。

没有设备级时间戳或标定时，本阶段只声称“容器级一致性”，不声称三路视频已经精确同步。

### 2.3 LeRobot 信号检查

对 `parquet_column` 流按 Episode 的 `dataset_from_index/dataset_to_index` 切片：

- 文件和列是否存在、Parquet 是否可读；
- state/action/timestamp 行数与 Episode 帧数是否一致；
- null、NaN、正负无穷；
- 实际向量形状；
- timestamp 是否严格递增。

这些检查能证明基础结构完整，但不能证明 action 的坐标系、单位、控制语义和机器人本体映射正确。因此通过后只到 C1，不能提前标记为策略训练就绪。

### 2.4 版本化规则与输出

规则文件：`configs/quality_rules.yaml`。

当前是 `edca_deterministic_baseline@0.1.0`。阈值是合成 PoC 的可审计起点，不被描述为适用于所有相机、任务和数据集的行业标准。生产使用时应以误阻断率和漏检率校准并升级规则版本。

`edca qc` 产生：

```text
output/
├── curated_manifest.json
├── quality_summary.json
├── quality_summary.md
├── quality_reports/
│   └── <episode_id>.json
└── evidence/
    └── <episode_id>/<stream>/<issue_frame>.ppm
```

`curated_manifest.json` 记录报告 URI、规则版本、问题数量、Gate 状态和 transformation，原始阶段一 Manifest 不被覆盖。

### 2.5 能力 Gate

| 结果 | Quality 状态 | 能力结果 | CLI |
| --- | --- | --- | --- |
| 无 error/blocker | pass（或只有 warning） | C0 → C1 | 退出码 0 |
| 任意 error/blocker | blocked | 保持/退回 C0 | 退出码 3 |
| 无可检查的受支持流 | blocked | 保持 C0 | 退出码 3 |

C1 的严格含义是“完成当前规则集定义的基础质检”，并不表示语义已标注、传感器已对齐或可以训练策略。

## 3. 异常评测

`scripts/generate_qc_eval_data.py` 从合成演示数据生成 6 个受控案例：

| Case | 预期 |
| --- | --- |
| clean_generic | 无问题 |
| black_head | 黑屏、低清晰度、冻结帧 |
| duration_mismatch | 多视角时长不一致 |
| missing_right | Profile 必需视角缺失 |
| clean_lerobot | 无问题 |
| bad_timestamp | 时间戳非严格递增 |

当前执行结果：

```text
17 automated tests passed
6 evaluation cases
Issue-code Precision: 1.000
Issue-code Recall:    1.000
```

这个 1.000 只说明规则在这 6 个“已知注入异常”的小型合成集合上符合预期。它不是生产精度，也不能直接写成“真实业务质检准确率 100%”。真实简历数字必须等到有权限的脱敏样本、人工金标和足够规模后再报告。

## 4. 关键工程取舍

### 4.1 没有引入深度模型

阶段二的问题都是底线、确定性检查。使用 ffprobe、PyAV 和 NumPy 的好处是：

- 结论可解释；
- 不需要 GPU；
- 可离线处理敏感视频；
- 阈值与版本可审计；
- 失败不会被大模型自由文本掩盖。

VLM 和 Agent 留到阶段三处理任务、阶段、结果和异常语义。

### 4.2 没有部署 CVAT/FiftyOne 等完整平台

本阶段的核心是“统一 Manifest 后能否正确质检并留证”，不是多人标注生产系统。部署账号、权限、任务分发和大型前端会扩大范围，却不增强当前核心证明。

### 4.3 没有声称精确多视角同步

MP4 的时长/FPS 接近，只能发现明显采集或导出异常。若后续拿到设备时间戳、RoboPocket/DM3 合法导出字段或相机标定，才能增加时钟漂移、帧级对齐和空间一致性检查。

## 5. 可复现命令

```bash
.venv/bin/python scripts/generate_demo_data.py --force

.venv/bin/edca import samples/generic_multiview \
  --profile configs/profiles/generic_multiview.yaml \
  --output outputs/generic

.venv/bin/edca qc outputs/generic/dataset_manifest.json \
  --rules configs/quality_rules.yaml \
  --output outputs/generic_qc

.venv/bin/python scripts/generate_qc_eval_data.py --force
.venv/bin/edca eval-qc \
  --suite configs/qc_eval_cases.yaml \
  --rules configs/quality_rules.yaml \
  --output outputs/qc_eval

.venv/bin/ruff check src tests scripts
.venv/bin/pytest
```

## 6. 当前限制

- 尚未测试真实 DM3/RoboPocket 导出，不能声称已经适配其私有格式；
- 视觉阈值只在合成基线上校准，真实手机数据必须重新评估；
- 冻结帧规则可能把真实的长时间静止误判，生产 Profile 应按任务调整；
- 不检测遮挡率、手/物体可见性和动作是否完成，这些属于阶段三语义工具；
- 不验证 state/action 的单位、坐标系和本体语义；
- 不做跨视角像素级或设备时间戳级精确同步；
- 当前处理是单机串行，PoC 没有为规模感堆叠队列或分布式组件。

## 7. 项目进度

| 内容 | 状态 |
| --- | --- |
| 需求、方案、开源调研 | 完成 |
| 阶段一：数据底座与接入 | 完成 |
| 阶段二：质检与能力分级 | 完成 |
| 阶段三：预标注 Agent 与复核 | 未开始 |
| 阶段四：导出、评测和交付 | 未开始 |

按完整项目工作量估算，当前约完成 **55%**。

## 8. 下一阶段

阶段三将围绕真正与 Agent 岗位相关、又符合业务边界的部分展开：

- 定义结构化语义标签和 AgentState；
- 把读取能力档案、QualityReport、关键帧/片段采样封装为工具；
- 根据单/多视角、任务文本、质检结果和已有模态动态路由；
- 接入一个 VLM 生成任务、对象、粗粒度阶段、结果和证据时间点；
- 对结构错误自动修复/重试，对低置信度和跨视角冲突转人工；
- 用固定 golden cases 评估路由正确率、结构化输出有效率和失败恢复。
