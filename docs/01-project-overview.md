# 多源具身数据治理与智能预标注 Agent：项目总览

> 暂定英文名：Embodied Data Curation Agent（EDCA）  
> 文档状态：v1.0 已完成（接入、质检、Agent、人审、导出和评测闭环已实现）  
> 项目定位：面向真实业务问题的实习生级技术验证（PoC），不是替代供应商完整平台的企业级产品

## 1. 一句话介绍

本项目实现一个面向具身智能训练数据的轻量数据治理 Agent：它能够接入两种以上结构不同的数据源，通过“格式读取器 + 厂商/数据集 Profile”将可用内容映射到统一的 Episode 数据模型，执行确定性的视频、轨迹与元数据质量检测，调用多模态模型生成结构化语义预标注，对低置信度或异常结果发起人工复核，并根据数据能力导出统一数据包或下游训练格式。

项目要证明的核心不是“一个实习生造出了万能标注平台”，而是：

1. 理解真实具身数据生产链路及供应商格式绑定问题；
2. 能把模糊的业务需求拆成数据协议、Reader/Profile、质检工具、Agent 工作流和评测闭环；
3. 能完成一个范围受控、可以运行、可以测量、可以演示的技术原型；
4. 能清楚说明统一格式的能力边界，不把“文件能转换”夸大成“不同机器人数据可以直接混合训练”。

## 2. 项目从哪里来

### 2.1 已知的真实业务场景

当前公司的数据采集流程使用穹彻智能提供的 RoboPocket 采集套件和 DM3 平台：采集人员佩戴头部、左手、右手三个 iPhone 视角，使用 RoboPocket App 录制抓取、整理等操作任务；任务由 DM3 下发，录制结果再上传至 DM3。

负责人提出的业务需求是：不同供应商的采集设备、数据格式和标注工具彼此绑定，公司希望降低对单一供应商全流程工具链的依赖，使可合法导出的多源数据能够进入公司自己的质检、标注和下游交付流程。

公开信息也能证明这种“采集—管理—训练”的完整工具链确实存在：

- [RoboPocket 论文与项目页面](https://robo-pocket.github.io/)描述了基于 iPhone 的采集、质量验证、多设备时空同步及数据回流；
- [Noematrix Toolchain](https://www.noematrix.ai/noematrix-toolchain)公开展示了数据采集、数据管理、模型训练和部署链路；
- [RoboPocket 论文](https://arxiv.org/abs/2603.05504)说明它不只是一个普通录像 App，而是与机器人学习数据闭环相关的采集系统。

### 2.2 必须诚实保留的未知项

目前没有取得 DM3 的正式导出文档、OpenAPI、SDK、字段字典或脱敏样例，因此本项目不能声称已经完成“DM3 接口对接”或“穹彻私有格式解析”。

项目第一版采用以下方式保持业务真实性：

- 为“多视角 MP4 + 任务元数据”定义一个公开的 `GenericMediaReader` 和脱敏 `VendorProfile`，用于模拟公司能够合法取得的 RoboPocket-like 导出包；
- 使用 LeRobot 与 HDF5 等公开数据验证“同一种容器存在不同字段语义、不同容器也能映射到统一模型”；
- 将 `Dm3Profile` 或专用 Reader 只保留为扩展点，直到公司正式提供导出样例或接口权限；
- 不破解 App、不抓取未授权接口、不绕过供应商权限。

因此，准确的项目表述应是：

> 基于负责人提出的跨供应商数据治理需求，主动设计并实现厂商中立的数据接入、质检和智能预标注 PoC。

而不是：

> 独立解决了所有供应商格式壁垒，替换了 DM3 平台。

## 3. 真正要解决的问题

“A 公司的数据只能用 A 的软件、B 公司的数据只能用 B 的软件”通常不是一个单点问题，而是五层差异叠加：

| 层级 | 常见差异 | 本项目能否处理 |
| --- | --- | --- |
| 文件与容器 | MP4、图片序列、HDF5、Zarr、Parquet、TFRecord、MCAP | 可以通过 Format Reader 逐步支持 |
| 目录与元数据 | Episode 如何划分、相机如何命名、时间戳在哪里、任务字段如何表示 | 可以映射到统一 Schema |
| 标签语义 | success/failure、动作阶段、对象类别、异常原因的定义不同 | 可以建立小型统一本体并保留原始标签 |
| 坐标与动作空间 | 关节角、末端位姿、绝对/相对动作、单位、坐标系不同 | 只能在元数据充分且映射明确时转换 |
| 采集硬件与本体 | 相机数量、标定、夹爪、机器人自由度和控制频率不同 | 不能靠改文件格式自动消除 |

项目重点解决前三层，并为第四层建立显式的能力检查。第五层属于机器人重定向、控制和策略适配问题，不在本 PoC 的承诺范围内。

这一区分非常重要：

> 统一数据管理，不等于统一机器人动作语义；统一存储格式，也不等于所有数据都能直接用于同一个模型训练。

## 4. 项目目标与非目标

### 4.1 第一版目标

1. 支持至少两类结构明显不同的数据源，并将第三类公开轨迹格式作为优先扩展；
2. 建立支持单视角、三视角及可变数量传感器流的统一 `CanonicalEpisode`；
3. 保留来源、校验和、转换记录和标签来源，保证结果可追溯；
4. 实现视频完整性、清晰度、曝光、冻结帧、时长及多视角一致性等基础质检；
5. 实现一个具备状态、工具调用、条件路由、失败处理和人工复核的多模态数据治理 Agent；
6. 对任务语义、动作阶段、成功状态及异常原因生成结构化预标注；
7. 支持人工确认、修改和驳回；
8. 根据输入能力导出统一标注包，并在条件满足时导出 LeRobot 数据集；
9. 建立 30～50 个 Episode 规模的评测集，报告真实指标。

### 4.2 第一版明确不做

- 不实现 DM3、RoboPocket 或其他供应商的未授权私有接口；
- 不承诺支持“所有公司、所有机器人、所有格式”；
- 不训练 VLA 或机器人控制策略；
- 不解决跨机器人本体的动作重定向问题；
- 不建设账号、计费、复杂权限、分布式集群和多租户等企业平台功能；
- 不自研完整视频标注前端；
- 不默认做逐帧检测框、Mask 和轨迹跟踪，除非后续确认它们是实际交付标签；
- 不为了简历堆叠 Spring Boot、Redis、Kafka、Kubernetes 等与 PoC 无直接关系的组件。

## 5. 用户能够看到的完整流程

假设用户拿到三个可合法处理的数据包：

- 数据源 A：头部、左手、右手三个 MP4，以及一个任务 JSON；
- 数据源 B：一个公开的 LeRobot v3 数据集，包含 Parquet、MP4 和元数据；
- 数据源 C（优先扩展）：一个公开的 HDF5 轨迹样例，包含状态、动作和外部/腕部相机数据。

项目执行过程如下：

1. 用户通过 CLI 或轻量页面注册数据目录和数据源类型；
2. 系统先由 Format Reader 解析物理存储，再由 Vendor/Dataset Profile 映射相机角色、字段语义、单位和任务元数据，生成统一 `CanonicalEpisode` 清单；
3. 系统计算源文件校验和，记录 Reader/Profile 版本，不修改原始文件；
4. 强制质检流程检查 Schema、视频可解码性和基础媒体指标；
5. 不满足最低要求的 Episode 被阻断并生成明确问题报告；
6. 通过基础质检的 Episode 进入 Agent；
7. Agent 根据视角数量、任务类型、已有元数据和质检结果选择需要调用的工具；
8. Agent 生成动作阶段、任务结果、异常原因、置信度及证据时间点；
9. 高置信度结果进入待确认区，低置信度、跨视角冲突或缺失字段结果进入重点复核区；
10. 人工批准或修改后，系统保存最终标签，同时保留模型原始结果和修改记录；
11. 系统按数据能力导出统一数据包，满足状态/动作要求的数据还可以导出为 LeRobot 格式；
12. 评测模块统计质检召回率、Agent 路由正确率、预标注准确率、人工修改率、耗时和成本。

## 6. 总体架构

```mermaid
flowchart LR
    A1["Generic 多视角视频包"] --> B["Format Reader"]
    A2["LeRobot v2.1 / v3"] --> B
    A3["优先扩展：HDF5 轨迹"] -.-> B
    A4["未来：RLDS / Zarr / MCAP / 合法 DM3 导出"] -.-> B

    B --> P["Vendor / Dataset Profile"]
    P --> C["CanonicalEpisode + Provenance + Capability"]
    C --> D["强制 Schema 校验与基础质检"]
    D -->|"严重异常"| E["阻断 / 重采 / 人工检查"]
    D -->|"可处理"| F["Data Curation Agent"]

    F --> G1["视频探测工具"]
    F --> G2["多视角一致性工具"]
    F --> G3["关键帧与片段工具"]
    F --> G4["VLM 语义标注工具"]
    F --> G5["结果校验与置信度工具"]

    G1 --> F
    G2 --> F
    G3 --> F
    G4 --> F
    G5 --> F

    F --> H{"是否需要人工复核"}
    H -->|"是"| I["轻量复核界面"]
    I --> J["Approved Annotation"]
    H -->|"否"| J
    J --> K1["EDCA 统一数据包"]
    J --> K2["条件满足时导出 LeRobot"]
    J --> L["评测与运行报告"]
```

### 6.1 为什么“强制质检”不交给 Agent 决定

文件能否打开、必填字段是否存在、视频是否损坏等规则是确定性的。让大模型决定是否运行这些检查，会增加成本和不确定性。

正确分工是：

- **确定性流水线**负责不能跳过的底线检查；
- **Agent**负责根据上下文选择可选工具、处理工具反馈、解释异常并决定复核路径；
- **人工**负责低置信度语义和高风险结论的最终确认。

## 7. 统一数据模型：CanonicalEpisode

### 7.1 设计原则

统一 Schema 不应把所有数据硬塞成“三视角”，而应把相机、位姿、动作等表示成可变数量的 `streams`：

- 三视角只是 RoboPocket 双手任务的一种配置；
- 单视角、双视角、腕部相机、外部相机都应能表示；
- 缺少某种模态不等于数据无效，但会降低它能支持的下游能力；
- 原始字段必须保留，映射过程必须可追踪；
- 坐标系、单位、时间基准和标定信息不能靠字段名猜测。

### 7.2 建议的核心结构

下面是概念性示例，最终用 Pydantic 模型和 JSON Schema 固化：

```json
{
  "schema_version": "0.1.0",
  "episode_id": "source_a__task_001__episode_0007",
  "source": {
    "type": "generic_multiview",
    "dataset_id": "demo_batch_01",
    "reader": {
      "id": "generic_media",
      "version": "0.1.0"
    },
    "profile": {
      "id": "generic_multiview_demo",
      "version": "0.1.0"
    }
  },
  "task": {
    "instruction": "将桌面上的杯子放入收纳盒",
    "language": "zh-CN",
    "task_id": "organize_cup"
  },
  "embodiment": {
    "kind": "human_demonstration",
    "device": "phone_wearable",
    "target_robot": null
  },
  "streams": [
    {
      "name": "camera.head.rgb",
      "modality": "rgb_video",
      "role": "head",
      "uri": "media/head.mp4",
      "clock_domain": "unknown",
      "timestamps_uri": null,
      "fps": 30.0,
      "required": true
    },
    {
      "name": "camera.left_hand.rgb",
      "modality": "rgb_video",
      "role": "left_hand",
      "uri": "media/left.mp4",
      "clock_domain": "unknown",
      "timestamps_uri": null,
      "fps": 30.0,
      "required": false
    },
    {
      "name": "camera.right_hand.rgb",
      "modality": "rgb_video",
      "role": "right_hand",
      "uri": "media/right.mp4",
      "clock_domain": "unknown",
      "timestamps_uri": null,
      "fps": 30.0,
      "required": false
    }
  ],
  "annotations": {
    "outcome": null,
    "segments": []
  },
  "quality": {
    "status": "pending",
    "issues": []
  },
  "provenance": {
    "raw_files_immutable": true,
    "transformations": [],
    "checksums": {}
  }
}
```

### 7.3 数据能力等级

系统不使用一个简单的 `valid=true/false` 掩盖能力差异，而是给每个 Episode 生成能力档案：

| 等级 | 含义 | 可支持的工作 |
| --- | --- | --- |
| C0 Registered | 文件已登记且来源可追溯 | 浏览、清点 |
| C1 Quality Checked | 基础媒体与 Schema 质检完成 | 筛除损坏数据 |
| C2 Semantic Ready | 有任务描述、阶段和结果标签 | 检索、统计、视频语义训练 |
| C3 Sensor Aligned | 有可靠时间戳、位姿/状态/动作及坐标说明 | 时序建模、机器人数据分析 |
| C4 Target Ready | 已完成目标模型要求的本体和动作字段映射 | 可交付给指定训练管线 |

三段普通 MP4 即使标注完整，也通常只能达到 C2；不能因为导出了一个类似 LeRobot 的目录，就宣称它已经变成 C4 机器人控制训练数据。

## 8. 数据接入：Format Reader + Vendor Profile

### 8.1 为什么不再把每家公司写成一个巨型 Adapter

“B 公司拿来一批数据”时，系统面对的是两个不同问题：

1. **物理格式怎么读**：文件是 MP4、Parquet、HDF5、Zarr 还是 MCAP，Episode 边界和时间戳存在哪里；
2. **字段是什么意思**：`cam_0` 是头部还是腕部相机，`action` 是关节位置还是末端增量，单位、坐标系和成功标签如何定义。

如果每家公司都做一个从文件解析到业务语义全部包办的 Adapter，会重复实现 MP4、HDF5 和 LeRobot 读取逻辑。项目改为两层：

- **Format Reader**：理解物理容器与目录结构，产出不带猜测的原始 Episode/Stream；
- **Vendor/Dataset Profile**：配置或代码化描述字段映射、相机角色、单位、坐标系、标签本体和必填能力。

同一个 LeRobot Reader 可以服务标准 LeRobot、Galaxea LeRobot 变体或其他兼容数据集；差异主要落在 Profile。同一个 HDF5 Reader 也可以由不同 Profile 指定键路径和动作语义。

### 8.2 核心接口

```python
class FormatReader(Protocol):
    def detect(self, source_path: Path) -> DetectionResult: ...
    def scan(self, source_path: Path) -> list[RawEpisodeRef]: ...
    def read(self, episode: RawEpisodeRef) -> RawEpisode: ...


class DatasetProfile(Protocol):
    profile_id: str

    def matches(self, raw: RawEpisode) -> MatchResult: ...
    def map_metadata(self, raw: RawEpisode) -> CanonicalMetadata: ...
    def map_streams(self, raw: RawEpisode) -> list[CanonicalStream]: ...
    def map_signals(self, raw: RawEpisode) -> list[CanonicalSignal]: ...
    def validate_semantics(self, episode: CanonicalEpisode) -> list[Issue]: ...
```

Reader 和 Profile 组合后才构成完整的 `SourceAdapter`。两者都只读取和映射，不偷偷修复源数据。转码、补帧、重采样、单位换算和时间偏移修正必须作为显式 `transformation` 记录。

### 8.3 新数据源的实际接入边界

| 主管拿来的数据 | 系统能做什么 | 需要新增什么 |
| --- | --- | --- |
| MP4/JSON，字段与已有约定一致 | 直接导入、质检、语义预标注 | 选择已有 Profile |
| MP4/JSON，但文件名和任务字段不同 | 复用读取和质检能力 | 新增 YAML Profile 与映射测试 |
| LeRobot v2.1/v3 兼容数据，但相机/动作字段不同 | 解析公共结构并进行能力检查 | 新增 Dataset Profile，不能靠字段名猜语义 |
| HDF5，键路径和数组形状有文档 | 读取轨迹、状态、动作和图像 | 新增/复用 HDF5 Profile |
| 新容器或加密二进制格式 | 暂时不能读取 | 开发新的 Format Reader，并取得格式说明 |
| 数据只在供应商云平台，无法合法导出 | 不能绕过平台接入 | 先取得导出权限、API 或脱敏样例 |

因此，“支持 ABCD 公司”在工程上应理解为：

> 系统提供稳定的接入协议，使新供应商通常只需增加 Profile，必要时再增加 Reader；它不等于任何未知私有文件第一次出现就能零配置自动识别。

### 8.4 MVP 接入范围

#### 必做一：GenericMediaReader + GenericProfile

输入为自建或脱敏的多视角视频包：

```text
episode_0007/
├── task.json
├── head.mp4
├── left.mp4
└── right.mp4
```

它代表“公司从某供应商合法导出后，至少能拿到视频和任务元数据”的最小业务场景。目录和字段由本项目定义，不能称为官方 RoboPocket/DM3 格式；三视角也只是这个 Profile 的要求，不是 Canonical Schema 的固定要求。

#### 必做二：LeRobotReader

优先读取公开 LeRobot v3；如果样例需要，再兼容 v2.1。Reader 负责 Parquet、MP4 和元数据中的 Episode 边界，Profile 负责相机角色、状态/动作语义和目标训练能力。

[LeRobotDataset v3](https://github.com/huggingface/lerobot/blob/main/docs/source/lerobot-dataset-v3.mdx)采用 Parquet 保存高频低维信号、MP4 保存视觉流，并使用元数据恢复 Episode 边界。可用 [GalaxeaVLA 的 LeRobot v2.1 变体](https://github.com/OpenGalaxea/GalaxeaVLA/blob/main/docs/dataset.md)验证“公共容器相近但字段与相机角色不同”的 Profile 价值。

#### 优先扩展：Hdf5TrajectoryReader

用一个公开、体量受控的 DROID-like 或 ALOHA/robomimic HDF5 样例验证另一类真实结构：数组中包含图像、状态、动作和时间序列，键路径由 Profile 指定。它不是为了追求“支持格式数量”，而是用于证明项目不仅能处理纯视频和 LeRobot。

### 8.5 后续接入

- `RldsReader`：验证 Episode/Step 嵌套结构和 DROID/Open X-Embodiment 数据；
- `UmiZarrReader`：验证 Zarr、轨迹和多相机数据；
- `McapReader`：读取 ROS/机器人 pub-sub 日志；
- `Dm3Profile` / `Dm3Reader`：仅在取得正式导出文档或授权样例后实现。

拿不到 DM3 样例不妨碍先完成架构和公开格式验证，但会限制事实表述：可以说“为 DM3-like 合法导出预留接入机制”，不能说“已经正式适配 DM3”。

## 9. 确定性视频与元数据质检

### 9.1 基础媒体检查

使用 FFmpeg/ffprobe 与 OpenCV 实现：

- 文件存在、大小和校验和；
- 容器、编码、分辨率、帧率、时长；
- 是否能够完整解码；
- 实际解码帧数与声明帧数是否异常；
- 黑屏、严重欠曝、过曝；
- 模糊度，例如拉普拉斯方差，但阈值需要按相机和场景标定；
- 重复帧、冻结帧和长时间静止；
- 异常短片段、空任务和不支持的编码。

### 9.2 多视角一致性

第一版检查：

- 视角数量与配置是否一致；
- 分辨率、帧率和时长差异；
- 开始/结束时间是否存在明显偏差；
- 是否有某一路大量丢帧或冻结。

必须区分三种“同步”：

1. **容器级一致性**：只能比较 MP4 时长、帧率和可用时间信息；
2. **内容级粗对齐**：可以用运动能量、音频峰值或视觉事件估计偏移；
3. **硬件时钟级同步**：需要原始时间戳或采集系统时钟信息，不能从普通 MP4 凭空恢复。

因此，在没有 RoboPocket 原始时间戳时，项目只能报告“粗对齐结果”，不能宣称实现毫米级、毫秒级同步。

### 9.3 质量报告

每个问题包含：

```text
issue_code       机器可读的问题编码
severity         info / warning / error / blocker
stream           受影响的数据流
time_range       发生时间范围
metric_value     观测值
threshold        使用的阈值
evidence         证据帧或日志
recommendation   接受、复核、修复或重采建议
```

## 10. Data Curation Agent

### 10.1 为什么这里适合使用 Agent

不同 Episode 的处理路径会随视角数量、模态、任务类型、质量结果和目标导出格式变化。例如：

- 三视角完整时执行跨视角语义一致性检查；
- 单视角数据跳过多视角检查，但仍可做任务阶段标注；
- 视频损坏时停止昂贵的 VLM 推理并生成重采/复核建议；
- 缺少任务描述时尝试生成候选描述，但强制人工确认；
- 缺少状态和动作时允许导出语义标注包，但拒绝标记为训练就绪；
- 多视角判断冲突时提取冲突时间段并发起重点复核。

这些分支需要上下文、工具反馈和持续状态，具备真正的 Agent 使用价值。

### 10.2 Agent 不负责什么

- 不决定是否跳过强制质检；
- 不直接修改原始数据；
- 不把模型自报的置信度当成唯一依据；
- 不在缺少字段时编造位姿、动作和标定；
- 不自动批准高风险或低置信度结果。

### 10.3 状态机

```mermaid
stateDiagram-v2
    [*] --> RECEIVED
    RECEIVED --> VALIDATING
    VALIDATING --> QC_BLOCKED: 严重异常
    VALIDATING --> CURATING: 基础质检通过
    CURATING --> AWAITING_REVIEW: 低置信度或冲突
    CURATING --> READY_TO_EXPORT: 高置信度且规则通过
    AWAITING_REVIEW --> CURATING: 要求重新分析
    AWAITING_REVIEW --> READY_TO_EXPORT: 人工批准或修正
    READY_TO_EXPORT --> EXPORTING
    EXPORTING --> DONE
    EXPORTING --> FAILED: 导出失败
    QC_BLOCKED --> [*]
    DONE --> [*]
    FAILED --> [*]
```

### 10.4 Agent 工具集

MVP 计划提供以下结构化工具：

| 工具 | 作用 | 是否调用模型 |
| --- | --- | --- |
| `inspect_episode` | 汇总模态、视角和能力档案 | 否 |
| `probe_video` | 返回视频技术参数和解码状态 | 否 |
| `get_quality_report` | 读取强制质检结果 | 否 |
| `compare_views` | 比较多视角时长、运动区间和语义冲突 | 部分可选 |
| `sample_evidence` | 抽关键帧、联系图或短片段 | 否 |
| `propose_task_semantics` | 生成任务描述、对象和候选动作阶段 | 是，VLM |
| `refine_phase_boundaries` | 在候选边界附近密集采样并修正时间段 | 可选 VLM + 规则 |
| `validate_annotation` | 检查 JSON Schema、时间覆盖和标签约束 | 否 |
| `create_review_task` | 生成带原因和证据的人工复核任务 | 否 |
| `export_bundle` | 选择并执行允许的导出器 | 否 |

所有工具使用 Pydantic 定义输入输出，Agent 不接收随意格式的字符串结果。

### 10.5 Agent 编排实现

建议使用 [LangGraph](https://github.com/langchain-ai/langgraph)实现显式状态图，因为它提供状态持久化、失败恢复和 Human-in-the-loop 能力，正好对应本项目需求。

但项目不会把业务逻辑埋进框架：

- 工具可以脱离 LangGraph 单独测试；
- 路由条件有确定性规则作为护栏；
- 模型供应商通过接口替换；
- Agent 的每一步保存 `input -> decision -> tool -> output -> next_state` 轨迹；
- 使用 SQLite 保存 PoC 状态，无需 Redis 和消息队列。

如果 LangGraph 带来的依赖或调试成本超过收益，也可以用 Python 显式状态机实现同一接口。简历价值来自状态、工具、路由、评测和异常处理，而不是框架名称。

## 11. 多模态语义预标注

### 11.1 先区分机器人数据中的四类“标注”

机器人训练数据里的“标注”不是单一工作。本项目把它拆成四层，避免把视频语义标签和机器人控制轨迹混为一谈：

| 层次 | 内容 | 主要来源 | 本项目职责 |
| --- | --- | --- | --- |
| 原生机器信号 | 关节状态、末端位姿、夹爪状态、控制指令、硬件时间戳 | 机器人/采集设备直接记录 | 读取、映射、校验；绝不由 AI 猜造 |
| 几何与同步加工 | 标定、坐标变换、SLAM/手部轨迹重建、精确跨设备同步 | 采集工具链或专用算法 | 读取已有结果；MVP 不从普通 MP4 重建完整控制轨迹 |
| 质量标签 | 模糊、曝光、冻结、缺帧、轨迹突变、视角不一致 | 规则与信号算法 | 自动生成问题、分数、证据和阻断结论 |
| 语义标签 | 任务、对象、阶段、成功/失败、异常原因、关键事件 | VLM 预标注 + 人工确认 | MVP 的 Agent 核心 |

这意味着本项目确实能显著减少“看视频、判断任务阶段和异常、填写结构化标签”的重复劳动，但不能把三路 iPhone 视频自动变成真实关节 action。后者需要设备输出、运动捕捉/SLAM、标定和机器人重定向等额外链路。

### 11.2 首版语义标注对象

第一版优先做 Episode 和时间段级语义，而不是重型逐帧视觉标注：

- 任务描述；
- 操作对象；
- 任务结果：success / failure / uncertain；
- 通用动作阶段；
- 异常原因；
- 每个结论的证据视角和时间范围。

建议使用两级标签：

- 一级通用阶段：`idle`、`approach`、`contact_or_grasp`、`manipulate_or_transport`、`release`、`retract`、`recovery`、`failure`；
- 二级任务语义：自然语言描述，例如“右手扶住收纳盒，左手将杯子放入盒中”。

一级标签便于跨数据源统计，二级标签保留折叠、整理、清洁等任务的具体语义。

### 11.3 粗到细的视频理解

直接把三路完整长视频发送给 VLM 成本高、边界也不稳定。首版采用粗到细流程：

1. 根据时长以固定间隔抽样；
2. 为不同视角生成带时间戳的联系图或短片段；
3. VLM 提出任务描述、粗粒度阶段和关键事件；
4. 在候选边界附近提高采样密度；
5. 用运动强度、跨视角一致性和规则约束修正边界；
6. 输出符合 JSON Schema 的结构化结果；
7. 校验失败最多重试一次，之后转人工复核。

VLM 采用可插拔接口。可以先使用具备视频/多图理解能力的云端模型快速验证，也可以实验开源的 [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)。模型选择不是项目核心，稳定的工具协议和评测才是。

### 11.4 置信度不能只问模型

最终置信度由多个证据组合：

- 输出是否通过结构化校验；
- 不同视角结论是否一致；
- 时间段是否存在重叠、空洞或越界；
- 同一问题重复推理是否稳定；
- 任务描述与候选标签是否匹配；
- 质检是否发现影响判断的模糊、遮挡或丢帧；
- 规则和模型是否冲突。

低置信度不是失败，而是 Agent 正确触发人工复核的理由。

### 11.5 人工还需要做什么

预标注之后，人工不是逐帧从零开始，而是：

1. 查看 Agent 给出的证据片段和质量问题；
2. 确认或修改任务结果、阶段边界和异常原因；
3. 对低置信度、遮挡和跨视角冲突样例做重点复核；
4. 如果目标训练管线需要动作/状态，确认源数据中的单位、坐标系和动作定义；
5. 批准后触发目标格式导出和最终 Schema 校验。

对纯视频数据，批准后可直接用于视频语义检索、VLM/VQA、成功判断或阶段识别等任务；对机器人策略训练，还必须具备并通过校验的状态、动作、时间戳和本体映射。系统会明确给出缺口，不用“导出成功”掩盖不可训练。

### 11.6 可选的检测与分割工具

如果后续确认业务确实需要操作对象的框、Mask 或跨帧轨迹，可以增加：

- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)：开放词汇目标检测；
- [SAM 2](https://github.com/facebookresearch/sam2)：图像/视频目标分割与传播。

它们不进入 MVP 必做项，原因是：模型部署和逐帧结果评测会显著扩大范围，而且当前最确定的业务痛点是格式、质检和语义标注，而不是实例分割。

## 12. 人工复核

第一版只实现轻量审核闭环：

- 查看三视角拼接预览或关键证据；
- 查看质量问题及发生时间；
- 查看 Agent 调用了哪些工具以及为什么；
- 修改任务描述、阶段起止时间、成功状态和异常原因；
- 批准、驳回或要求重新分析；
- 保存模型结果、人工结果和修改差异。

界面可以使用 Streamlit 快速完成。多模态时间线可选接入 [Rerun](https://github.com/rerun-io/rerun)进行可视化，不重写成熟的机器人时序查看器。

如果项目以后进入多人生产标注阶段，再评估 [CVAT](https://github.com/cvat-ai/cvat)、[FiftyOne](https://github.com/voxel51/fiftyone) 或 [Label Studio](https://github.com/HumanSignal/label-studio)。PoC 阶段不部署它们的完整服务。

## 13. 导出策略

### 13.1 EDCA 统一数据包

任何达到 C1 以上的数据都可以导出为项目自己的开放包：

```text
export/episode_0007/
├── manifest.json
├── annotations.json
├── quality_report.json
├── provenance.json
└── media/
    ├── head.mp4
    ├── left.mp4
    └── right.mp4
```

此格式用于统一浏览、质检、语义标注和后续再转换，不承诺可以直接训练机器人策略。

### 13.2 LeRobot 导出

[LeRobot](https://github.com/huggingface/lerobot)是值得对接的下游格式，因为它明确组织了多相机视频、状态、动作、时间戳、任务和 Episode 元数据。

但导出器必须做能力检查：

- 只有视频和任务标签：导出 EDCA 包，不伪造 action；
- 有可靠状态、动作和时间戳：允许映射到 LeRobot；
- 坐标和动作含义不明确：阻止 C4 标记，并报告缺失信息；
- 输出中保留原始来源和转换版本。

### 13.3 未来导出

- RLDS：适合以 Episode/Step 方式交付给 TensorFlow 生态；
- MCAP：适合机器人消息日志和 ROS 生态；
- 客户自定义格式：通过 exporter 插件实现，不污染内部 Schema。

## 14. GitHub 开源方案调研与取舍

完整仓库核查、代码阅读入口和采用矩阵见 [02-open-source-project-research.md](./02-open-source-project-research.md)。与本项目最接近、开发前必须重点阅读的项目是：

| 优先级 | 开源项目 | 最接近的能力 | 本项目的取舍 |
| --- | --- | --- | --- |
| P0 | [Forge](https://github.com/arpitg1304/forge) | 多格式 Reader/Writer、统一 Episode/Frame、格式探测、质检、过滤与可视化 | 先做兼容性 Spike；重点借鉴 canonical model、registry 和 quality 结构，不直接复制整个项目 |
| P0 | [Any4LeRobot](https://github.com/Tavish9/any4lerobot) | Open X、AgiBot、RoboMIND、LIBERO 等到 LeRobot 的真实转换脚本，以及通用转换流水线 | 借鉴“通用执行管线 + 数据集专属 Adapter”的分层和字段映射测试 |
| P0 | [RoboInter](https://github.com/InternRobotics/RoboInter) | VLM 语言预标注、阶段/技能/接触事件、SAM2、人工复核和多轮质检 | 借鉴小型语义本体和 Human-in-the-loop；MVP 不复制十余类密集视觉标注 |
| P0 | [LeRobot](https://github.com/huggingface/lerobot) | 多相机视频、Parquet 信号、Episode 元数据和训练接口 | 作为首要公开输入/输出格式；内部 Schema 仍允许“不具备 action”的 C1/C2 数据 |
| P1 | [LeRobot Episode Scoring Toolkit](https://github.com/RoboticsData/score_lerobot_episodes) | 清晰度、平滑度、路径效率、碰撞代理、运行时和 VLM 成功评分 | 借鉴指标接口和基线；阈值必须在本项目数据上重新校准 |
| P1 | [Robo-DM](https://github.com/BerkeleyAutomation/robodm) | 多模态轨迹存储、懒加载、视频压缩以及 RLDS/HDF5 兼容 | 作为存储与 I/O 设计参考；其代码仍在重构，MVP 不将 `.vla` 作为内部格式 |
| P1 | [Rerun](https://github.com/rerun-io/rerun) / [LangGraph](https://github.com/langchain-ai/langgraph) | 时序查看器 / 有状态 Agent 与人工暂停 | 优先复用成熟组件；领域 Schema、工具和策略由本项目实现 |

### 14.1 调研后形成的关键结论

1. **内部 Canonical Schema 与下游训练格式应解耦。** LeRobot、RLDS、GR00T 都在演进，内部模型必须能够表达“尚未训练就绪”的数据。
2. **接入应拆成 Reader 与 Profile。** Forge 证明 canonical model + Reader/Writer 可行，Any4LeRobot 则证明执行管线可以通用，但每个数据集仍需要自己的字段和任务语义映射。
3. **原始数据和加工数据必须分离。** DROID 同时提供 raw 与 RLDS，说明原始保真和训练效率是两种不同目标。
4. **本体和模态信息必须显式配置。** GR00T 的 modality config 和 embodiment tag 证明，字段统一后仍需说明物理语义。
5. **数据质检不是新概念，但跨源能力治理与解释闭环仍有项目价值。** Forge 和 Episode Scoring Toolkit 已提供不少指标，本项目应复用算法思想，把差异化放在能力分级、证据、厂商 Profile 和 Agent 决策上。
6. **RoboInter 证明“VLM 预标注 + 人工确认”是合理路径。** 但本项目只做与当前业务确定相关的任务、阶段、结果和异常标签。
7. **完整标注平台没有必要重造。** CVAT、FiftyOne、Label Studio 和 Rerun 已覆盖大量通用能力，本项目只实现最小复核闭环。

## 15. 技术选型

### 15.1 建议栈

| 模块 | 技术 | 原因 |
| --- | --- | --- |
| 语言 | Python 3.11，必要时按模型依赖降至 3.10 | 数据、视频、模型和 Agent 生态集中 |
| Schema | Pydantic + JSON Schema | 强类型工具协议、校验和结构化输出 |
| CLI | Typer | 便于实现 import/qc/curate/export/eval 命令 |
| 视频处理 | FFmpeg/ffprobe + OpenCV | 媒体探测、解码、抽帧和质量指标成熟 |
| 表格信号 | PyArrow/Parquet | 与 LeRobot 等格式兼容，按需引入 |
| Agent | LangGraph 或自研显式状态机 | 状态、条件路由、暂停复核、恢复执行 |
| 模型接口 | 自定义 `VisionLanguageModel` 协议 | 云端和本地模型可替换 |
| 状态存储 | SQLite | 足够支持单机 PoC 和运行轨迹查询 |
| 复核界面 | Streamlit；Rerun 可选 | 快速完成闭环，避免前端巨型工程 |
| 测试 | pytest | 工具、Reader/Profile、路由和端到端测试 |
| 日志 | Python structured logging / JSONL trace | 可复盘 Agent 每一步 |

### 15.2 暂不引入的组件

- Java/Spring Boot：当前没有独立高并发服务需求；
- Redis/Kafka/Celery：本地异步或进程池足够；
- Kubernetes：不存在需要编排的生产集群；
- 大型数据库：SQLite 和文件 manifest 足够；
- 自研 Vue 标注平台：偏离 Agent 和数据治理核心。

如果以后出现多人协作、长任务队列或独立模型服务，再通过真实瓶颈驱动升级，而不是提前堆栈。

## 16. 推荐代码结构

```text
weface_project/
├── docs/
│   ├── 01-project-overview.md
│   └── 02-open-source-project-research.md
├── configs/
│   ├── label_ontology.yaml
│   ├── quality_rules.yaml
│   ├── profiles/
│   │   ├── generic_multiview.yaml
│   │   └── galaxea_lerobot_v21.yaml
│   └── model.example.yaml
├── src/edca/
│   ├── domain/
│   │   ├── episode.py
│   │   ├── annotation.py
│   │   └── quality.py
│   ├── ingest/
│   │   ├── readers/
│   │   │   ├── generic_media.py
│   │   │   ├── lerobot.py
│   │   │   └── hdf5.py
│   │   ├── profiles/
│   │   ├── registry.py
│   │   └── normalizer.py
│   ├── qc/
│   │   ├── media_probe.py
│   │   ├── frame_quality.py
│   │   └── multiview.py
│   ├── agent/
│   │   ├── state.py
│   │   ├── graph.py
│   │   ├── policies.py
│   │   └── prompts.py
│   ├── tools/
│   ├── models/
│   ├── review/
│   ├── exporters/
│   ├── evals/
│   └── cli.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── samples/
│   └── README.md
├── pyproject.toml
└── README.md
```

## 17. 实施路线

### 阶段 0：开源兼容性 Spike 与业务口径（3～4 天）

- 确定第一版标签本体；
- 用自录或公开素材制作 5～10 个 GenericMultiView Episode；
- 选择体量小的 LeRobot 与 HDF5 公共样例；
- 用 Forge 对样例执行 inspect/quality/convert，判断采用其库、包一层还是只借鉴设计；
- 阅读并运行 Any4LeRobot 的一个转换器，确认 Dataset Profile 所需字段；
- 阅读 RoboInter 的语言标注 Schema 和人工复核流程，不安装其完整重型模型栈；
- 用 ADR 记录“复用、包装、借鉴、自研”的决定及原因；
- 记录哪些字段来自真实来源，哪些是测试构造；
- 明确公司数据不可公开、不可提交到 GitHub。

验收：样例可访问，开源选型有可复现结论，业务边界写清楚。

### 阶段 1：Schema、Reader 与 Profile（约 1～1.5 周）

- 完成 Pydantic 数据模型和 JSON Schema；
- 实现 GenericMediaReader + GenericProfile；
- 实现 LeRobotReader + 至少一个标准 Profile；
- 若时间允许，实现 HDF5 Reader + 一个公开数据集 Profile；
- 记录 checksum、reader/profile version 和 transformation；
- 实现 `edca import` 与 `edca inspect`。

验收：至少两类物理格式产生统一 Episode manifest；更换 Profile 可改变语义映射而不修改 Reader；原始文件不被修改。

### 阶段 2：确定性质检（约 1 周）

- 接入 ffprobe；
- 完成解码、时长、帧率、模糊、曝光、黑屏和冻结帧检查；
- 完成基础多视角一致性检查；
- 生成机器可读和人类可读报告；
- 构造损坏、截断、错帧率等测试样例。

验收：已知异常能够稳定检出，每条结论有指标和证据。

### 阶段 3：Agent 与语义预标注（1～2 周）

- 定义 AgentState 和工具协议；
- 实现状态图、条件路由和运行轨迹；
- 实现关键帧/联系图工具；
- 接入一个 VLM，输出任务、阶段、结果和证据；
- 实现结构校验、一次重试和低置信度转人工；
- 建立 Agent 路由 golden cases。

验收：至少覆盖单视角、三视角、损坏视频、缺任务、跨视角冲突五类路径。

### 阶段 4：复核、导出与评测（约 1 周）

- 完成轻量复核页面；
- 保存修改前后差异；
- 实现 EDCA Bundle 导出；
- 实现有条件的 LeRobot 导出与能力拒绝；
- 在 30～50 个 Episode 上完成评测；
- 生成演示视频、架构图和结果报告。

验收：从导入到复核、导出、评测形成完整闭环。

核心 MVP 控制在约 4～6 周；如果加入 HDF5 第三类输入和额外模型实验，整体约 5～7 周。具体取决于可用数据、VLM 接入和 LeRobot 版本兼容情况。

## 18. 测试与评测

### 18.1 测试层次

- **单元测试**：Schema、Reader 解析、Profile 字段/单位映射、每个质检工具、导出器；
- **Profile 契约测试**：必填流、键路径、形状、单位、坐标系和能力声明必须与 fixture 一致；
- **契约测试**：所有工具输入输出满足 Pydantic Schema；
- **Golden 路由测试**：给定能力档案和质量报告，Agent 应选择正确路径；
- **集成测试**：从导入一个 Episode 到生成导出包；
- **回归测试**：固定样例在修改后不出现标签、路由和格式退化。

### 18.2 评测集

建议人工建立 30～50 个 Episode 的小型金标集：

- 单视角与三视角；
- 正常、失败和不确定任务；
- 模糊、黑屏、冻结、时长不一致等人为注入异常；
- 简单抓放与较复杂整理任务；
- 有任务文本和无任务文本。

### 18.3 指标

| 维度 | 指标 |
| --- | --- |
| 接入 | Episode 转换成功率、字段保真率、Profile 映射覆盖率、Schema 通过率 |
| 质检 | 异常 Precision/Recall、误阻断率、单 Episode 耗时 |
| Agent | 路由准确率、工具调用成功率、工作流完成率、失败恢复率 |
| 语义 | 任务结果准确率、动作阶段 F1、时间段 IoU |
| 人机协作 | 低置信度异常召回率、人工修改率、平均复核耗时 |
| 工程 | 结构化输出有效率、平均延迟、每 Episode 模型成本 |

不能预先填写“效率提升 X%”。只有基线定义清楚并完成真实测量后，数字才可以进入项目报告或简历。

## 19. 最终演示应该长什么样

一个有说服力的 5～8 分钟演示可以这样安排：

1. 展示两个结构不同的数据源，并在完成优先扩展后增加 HDF5 第三类样例；
2. 分别执行 import，查看统一 `CanonicalEpisode`；
3. 导入一个时长不一致或冻结帧样例，展示确定性质检证据；
4. 导入一个正常三视角任务，展示 Agent 选择多视角语义路径；
5. 展示 Agent 的工具调用轨迹，而不是只展示最终文本；
6. 展示动作阶段、成功状态和证据时间点；
7. 将一个低置信度结果送入人工复核并修改；
8. 导出 EDCA Bundle；
9. 尝试把纯视频数据导出为训练就绪格式，展示系统正确拒绝并说明缺少 action/state；
10. 展示评测报告和真实数据。

第 9 步尤其重要：能够拒绝不成立的转换，比“任何数据都显示转换成功”更能证明项目理解了具身数据的真实边界。

## 20. 风险与应对

| 风险 | 后果 | 应对 |
| --- | --- | --- |
| 无法取得 DM3 导出样例 | 不能直接验证供应商适配 | 使用公开格式和自建 Generic 包；接口留扩展点，不虚构完成度 |
| 公司数据涉及客户、人员或商业秘密 | 不能公开或用于云端模型 | 只使用脱敏/自建/公开数据；模型调用前做数据合规判断 |
| VLM 对长视频边界不稳定 | 标签误差大、成本高 | 粗到细抽样、规则校验、证据输出和人工复核 |
| 多视角没有原始时间戳 | 无法做精确同步 | 明确只做容器一致性和内容级粗对齐 |
| LeRobot 等格式持续演进 | 接入逻辑容易失效 | Reader/Profile 版本化、契约测试、内部 Schema 与导出解耦 |
| 项目范围膨胀 | 做不完且主线不清楚 | 检测/分割、RLDS、MCAP、分布式系统均放到可选阶段 |
| Agent 变成固定脚本套壳 | 无法体现 Agent 技术含量 | 设计真实分支、工具反馈、状态恢复、人工暂停和路由评测 |

## 21. 项目完成后的事实表达边界

如果项目按本方案真正完成，可以准确地说：

- 基于公司负责人提出的跨供应商具身数据治理需求，完成技术方案拆解与 PoC；
- 设计统一 Episode Schema、Format Reader 与 Dataset Profile；按实际完成情况说明接入的公开/自建格式数量；
- 实现视频质量检测、多模态语义预标注、Agent 工具编排和人工复核闭环；
- 通过实际评测集验证接入、质检、Agent 路由和预标注效果。

在没有对应事实前，不能说：

- 已正式接入 DM3 API；
- 已适配穹彻及多家商业供应商私有格式；
- 系统已经在公司生产环境部署；
- 已处理 X TB 数据或提升 X% 效率；
- 纯视频已经转换成可直接训练任意机器人的标准数据；
- 项目是由自己发现的公司核心问题——需求来源应如实说明是负责人提出，主动性体现在技术实现。

## 22. 后续文档计划

本总览确定方向后，建议继续补充：

1. `02-open-source-project-research.md`：已完成；开源仓库、代码入口、采用矩阵和开发前 Spike；
2. `03-requirements-and-scope.md`：用户故事、验收标准、非功能需求；
3. `04-canonical-episode-schema.md`：字段、时间、坐标、单位和版本策略；
4. `05-ingestion-design.md`：Reader/Profile 契约和首批数据源映射；
5. `06-quality-control.md`：质检算法、阈值和异常样例；
6. `07-agent-design.md`：状态图、工具协议、提示词、护栏和恢复策略；
7. `08-evaluation-plan.md`：金标集、指标、基线和实验记录；
8. `09-implementation-roadmap.md`：任务拆分和每周交付物。

---

## 结论

这个项目最有价值的部分不是页面数量，也不是使用了多少框架，而是形成以下完整闭环：

> 多源数据接入 → 统一但不过度承诺的 Schema → 确定性质检 → Agent 按上下文编排多模态工具 → 低置信度人工复核 → 按能力导出 → 用真实指标评测。

它既贴合当前公司的真实业务问题，又能展示 Agent 岗位关心的工具调用、状态管理、动态路由、结构化输出、异常恢复、Human-in-the-loop 和系统评测，同时将工作量控制在一个实习生可以真正完成并讲透的范围内。
