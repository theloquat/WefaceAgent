# 具身数据治理与预标注开源项目调研

> 调研日期：2026-07-26  
> 文档目的：为 EDCA 开发确定“复用、包装、借鉴、自研、暂不采用”的边界  
> 关联方案：[01-project-overview.md](./01-project-overview.md)

## 1. 结论先行

社区中已经存在机器人数据格式转换、质量评分、可视化和半自动标注项目，因此 EDCA 不应把“重新实现十种格式转换器”当作主要价值。

调研后，最值得开发前深入阅读和试跑的五个项目是：

| 项目 | 与 EDCA 最接近的部分 | 初步决定 |
| --- | --- | --- |
| [Forge](https://github.com/arpitg1304/forge) | 多格式 Reader/Writer、Canonical Episode/Frame、质检、过滤、切分和可视化 | P0：做兼容性 Spike；借鉴架构，是否作为依赖由实测决定 |
| [Any4LeRobot](https://github.com/Tavish9/any4lerobot) | 多个真实数据集到 LeRobot 的转换器，以及通用转换执行管线 | P0：重点阅读 Adapter 与任务拆分；作为字段映射样例库 |
| [RoboInter](https://github.com/InternRobotics/RoboInter) | VLM 语言预标注、动作片段、SAM2、人工复核和多轮质检 | P0：借鉴标注本体和 Human-in-the-loop，不复制完整研究套件 |
| [LeRobot](https://github.com/huggingface/lerobot) | 公开机器人数据格式、数据加载、可视化和训练接口 | P0：作为首要公开输入/输出规范与测试源 |
| [LeRobot Episode Scoring Toolkit](https://github.com/RoboticsData/score_lerobot_episodes) | 视觉、运动学、运行时和 VLM 成功评分 | P1：借鉴指标接口和基线实现，重新校准阈值 |

没有一个仓库完整覆盖 EDCA 的目标：

- Forge 最接近“格式中台 + 质检”，但不负责公司的厂商语义 Profile 和面向业务的标注 Agent；
- Any4LeRobot 有很多真实转换代码，但中心目标是生成 LeRobot，不是统一治理和人工复核；
- RoboInter 的标注能力很强，但范围偏研究型密集标注，不解决供应商格式接入；
- LeRobot 是训练数据格式和生态，不是厂商中立的原始数据治理层；
- Episode Scoring Toolkit 面向 LeRobot 质量过滤，不解决多源接入和能力分级。

因此 EDCA 的合理差异化是：

> 在成熟开源格式和算法之上，实现 Format Reader + Vendor Profile、能力分级、可追溯质检、语义预标注 Agent、低置信度人工复核和按能力导出。

## 2. 调研标准

每个项目按以下问题评估：

1. 是否直接解决机器人数据，而不是普通图片标注；
2. 是否有真实代码，而不只是论文或产品宣传；
3. 是否覆盖格式读取、Schema、质量、语义标注、人工复核或训练导出中的一环；
4. 能否在单机 PoC 中使用；
5. 是否会把项目范围推成企业级巨无霸；
6. 许可证、依赖、活跃度和版本变化是否可控；
7. 使用它以后，EDCA 是否仍然有清楚、可面试解释的自主技术贡献。

本文的“成熟度”是基于仓库结构、文档、测试入口和项目声明的工程判断，不等于正式安全审计。真正引入依赖前仍需固定 commit、运行测试并复核许可证。

## 3. 调研后确定的目标架构

```mermaid
flowchart LR
    A["合法导出的本地数据 / 公共数据"] --> B["Format Reader"]
    B --> C["Vendor / Dataset Profile"]
    C --> D["CanonicalEpisode"]
    D --> E["确定性质检与能力分级"]
    E --> F["Data Curation Agent"]
    F --> G["VLM / 片段 / 可选检测分割工具"]
    F --> H["人工复核"]
    H --> I["EDCA Bundle / LeRobot Exporter"]

    J["Forge / LeRobot / Robo-DM"] -.->|"参考或复用读取与存储"| B
    K["Any4LeRobot"] -.->|"参考真实字段映射"| C
    L["Scoring Toolkit"] -.->|"参考质量指标"| E
    M["RoboInter"] -.->|"参考标注本体与复核"| F
    N["Rerun / LangGraph"] -.->|"复用查看与编排能力"| H
```

这套架构不是为了显得层次多，而是分开三个经常被混在一起的问题：

- Reader 回答“文件怎么读”；
- Profile 回答“字段在这个厂商/数据集里是什么意思”；
- Agent 回答“针对这一条数据，下一步调用什么工具、是否需要人工复核”。

## 4. P0：开发前必须精读的项目

### 4.1 Forge：最接近 EDCA 数据底座

仓库：[arpitg1304/forge](https://github.com/arpitg1304/forge)  
架构文档：[docs/architecture.md](https://github.com/arpitg1304/forge/blob/main/docs/architecture.md)

Forge 明确采用 hub-and-spoke 架构：

```text
Source Format -> Format Reader -> Episode/Frame -> Writer / Quality / Viewer
```

其公开架构列出的 Reader 覆盖 RLDS、LeRobot v2/v3、Zarr、HDF5、MCAP 和 ROS bag，并把数据归一成 `Episode`、`Frame` 与懒加载图像。CLI 还包含 inspect、convert、quality、filter 和 visualize 等命令。

最值得阅读的代码区域：

```text
forge/core/models.py
forge/core/protocols.py
forge/formats/registry.py
forge/formats/lerobot_v3/
forge/formats/hdf5/
forge/quality/
forge/filter/
forge/visualize/
```

值得借鉴：

- Reader/Writer 协议与格式注册表；
- 自动格式探测；
- LazyImage，避免扫描阶段解码所有视频；
- Canonical Episode/Frame 作为中间表示；
- 质量模块与读取模块解耦；
- HDF5、LeRobot、MCAP 等真实实现和测试思路；
- 转换过程按 Episode 流式执行，而不是一次性加载全量数据。

不能直接照搬：

- Forge 的 Canonical Frame 主要围绕 `images/state/action`，EDCA 还需要来源证据、能力等级、标签来源、时间基准、坐标语义和人工修改记录；
- EDCA 需要 Vendor Profile，不能只根据容器自动猜相机角色和 action 语义；
- Forge 是较新的社区项目，仓库也在扩展 Catalog/Studio 等能力；引入前要验证当前 commit、可选依赖和实际样例；
- EDCA 的主要亮点不应变成“给 Forge 做了一个薄 UI”。

初步决定：

> 先把 Forge 当作参考实现和候选底层库。完成 Spike 后，在“直接依赖”“封装部分 Reader/quality”“只借鉴接口”三者中做 ADR 决策。

### 4.2 Any4LeRobot：真实转换器与 Profile 样例库

仓库：[Tavish9/any4lerobot](https://github.com/Tavish9/any4lerobot)  
通用转换器：[generic_converter](https://github.com/Tavish9/any4lerobot/tree/main/generic_converter)

该项目公开包含：

- Open X-Embodiment -> LeRobot；
- AgiBotWorld -> LeRobot；
- RoboMIND -> LeRobot；
- LIBERO -> LeRobot；
- RoboCasa -> LeRobot；
- LeRobot -> RLDS；
- LeRobot v1.6/v2.0/v2.1/v3.0 之间的版本转换；
- 多源 LeRobot 数据集合并。

其 `generic_converter` 将职责拆成：

- 通用管线负责并行任务、临时数据集、聚合、清理和上传；
- 数据集 Adapter 负责发现原始任务、读取一个子集、将原始 Episode 映射为 LeRobot frame；
- 任务特有信息保存在 `ConversionTask.metadata`，通用管线不理解厂商字段。

这与 EDCA 的关系非常直接：转换执行可以通用，但数据集字段语义不能通用。

重点阅读：

```text
generic_converter/adapter.py
generic_converter/pipeline.py
generic_converter/utils.py
agibot2lerobot/
robomind2lerobot/
openx2lerobot/
```

值得借鉴：

- `BaseAdapter` 与 `ConversionTask` 的最小契约；
- 大数据集按可独立任务拆分、生成临时结果后聚合；
- 每个来源显式声明 fps、robot type、features 和 task；
- 版本转换与来源转换分开；
- 用真实转换脚本验证 Profile 字段，而不是只设计抽象接口。

初步决定：

> 不把 Any4LeRobot 作为 EDCA 的主框架；把它作为 Reader/Profile 实现的现实参照，并选一个转换器做字段映射对照测试。

### 4.3 RoboInter：最接近语义预标注闭环

仓库：[InternRobotics/RoboInter](https://github.com/InternRobotics/RoboInter)  
工具文档：[RoboInterTools/README.md](https://github.com/InternRobotics/RoboInter/blob/main/RoboInterTools/README.md)

RoboInter-Tools 的流程包括：

1. VLM/ChatGPT 生成视频级和片段级语言草稿；
2. 人工做任务拆解、时间片段、原子技能、语言描述和接触帧确认；
3. 交叉检查与抽样验收；
4. 分割侧由人工提示 SAM2，再进行 Mask 传播；
5. 质量不够时进入下一轮修正，直到完成或标记困难样本。

RoboInter 公布的标注类型包括：

- 时间片段、任务语言、子任务、原子技能；
- 目标 Mask、目标框、放置候选区域；
- 夹爪轨迹、夹爪框、接触帧；
- 接触位姿、可供性框和接触点。

其工具是 Qt 客户端 + Flask 服务端 + SAM2 批处理，多用户任务池和结果文件也已经实现。

值得借鉴：

- “模型草稿 -> 人工修订 -> 交叉检查 -> 抽样验收”的闭环；
- 时间片段、子任务、技能、结果和接触事件的层次；
- 分割不是一次推理完成，而是人工提示与多轮质量检查；
- 标注结果必须和时间轴对齐；
- 研究型 dense annotation 可以逐步启用，不应一次全部实现。

EDCA 的范围取舍：

- MVP 只做任务描述、对象、通用阶段、成功/失败、异常原因和证据时间点；
- 接触帧可作为后续高价值标签；
- Mask、6D 位姿、接触点和未来轨迹不进入 MVP；
- 不复制 RoboInter 的 Qt/Flask 多用户平台，用轻量复核页完成单机闭环；
- 不把“调用一次 VLM 生成文本”称为 Agent，必须保留工具选择、状态、失败处理和复核分支。

初步决定：

> 借鉴其标注 Schema、预标注/复核路径和困难样本处理；实现更小但与公司场景一致的语义闭环。

### 4.4 LeRobot：首要交换格式，不是内部唯一真相

仓库：[huggingface/lerobot](https://github.com/huggingface/lerobot)  
v3 设计：[LeRobotDataset v3](https://github.com/huggingface/lerobot/blob/main/docs/source/lerobot-dataset-v3.mdx)  
迁移真实数据：[Porting datasets](https://github.com/huggingface/lerobot/blob/main/docs/source/porting_datasets_v3.mdx)

LeRobot v3 的关键设计是：

- 高频低维信号使用 Parquet；
- 视觉流使用按相机分开的 MP4；
- 多个 Episode 可以共享较大的 Parquet/MP4 shard；
- Episode 边界由 metadata 恢复，不等同于文件边界；
- task、feature、shape、dtype、统计量和路径模板都有显式元数据；
- 可直接接入 LeRobot 的训练、流式加载和可视化生态。

值得借鉴或复用：

- v3 Reader/Writer 和官方数据类；
- feature、task 和 episode metadata；
- 视频和低维信号分离；
- 导出后的 reopen 校验；
- 用 Rerun 查看视频、状态和 action。

需要保留的边界：

- 只有 MP4 和任务描述的三视角人类示教，不应伪造 action 以满足 LeRobot；
- EDCA 内部 Schema 要能表达 C1/C2 的“有用但非策略训练就绪”数据；
- v2.1 与 v3 都仍可能出现在公开项目中，Reader 要版本化；
- LeRobot 兼容不代表不同本体数据可以直接混合训练。

初步决定：

> 官方 LeRobot 库用于读取、写出和验证；EDCA 的 CanonicalEpisode 仍独立于 LeRobot 版本。

### 4.5 LeRobot Episode Scoring Toolkit：质检基线

仓库：[RoboticsData/score_lerobot_episodes](https://github.com/RoboticsData/score_lerobot_episodes)

该项目实现或声明的 Episode 评分维度包括：

- 视觉清晰度、曝光和低光；
- 关节二阶导数平滑度；
- 关节空间路径效率；
- 突然加速度/碰撞代理；
- 结束阶段关节稳定性；
- 夹爪一致性；
- actuator saturation；
- Episode 时长异常；
- 可选 VLM 任务成功判断；
- 按阈值过滤并比较训练前后结果。

重点阅读：

```text
src/score_lerobot_episodes/scores/
src/score_lerobot_episodes/evaluation.py
src/score_lerobot_episodes/corrupt.py
score_dataset.py
```

值得借鉴：

- 每个维度独立评分，再生成聚合结果；
- 构造腐化样例验证质检；
- 过滤前后训练对照是最强的最终价值验证；
- 视觉规则和 VLM 成功判断分开。

注意：

- 突变不一定是碰撞，静止不一定是坏数据，所有阈值都与机器人和任务有关；
- EDCA 应输出原始指标、阈值、证据和规则版本，不能只留一个 0～1 总分；
- 纯视频没有关节和 action 时，只运行可用指标并降低 capability，不能补造信号。

初步决定：

> 借鉴模块接口、腐化测试和指标定义；优先自有可解释 `Issue` 输出，不照搬单一总分。

## 5. P1：强相关参考项目

### 5.1 Robo-DM：存储、压缩与懒加载

仓库：[BerkeleyAutomation/robodm](https://github.com/BerkeleyAutomation/robodm)

Robo-DM 面向多模态机器人轨迹的采集、存储和读取，公开支持图像、视频、传感器、自定义 feature、多种视频编码，以及 Open X、Hugging Face、RLDS、HDF5 等兼容入口。它还强调 active metadata、lazy loading、压缩和分布式数据切分。

借鉴点：

- 分层 feature name，例如 `sensors/camera/front/rgb`；
- 图像自动视频化和按需加载；
- 写入采集格式与读取训练格式统一；
- 存储性能和业务 Schema 分开考虑。

风险与决定：

- 仓库明确说明正在大规模重构；
- `.vla` 是其轨迹容器，不应在未验证生态兼容前成为 EDCA 内部格式；
- MVP 使用原文件 + manifest + Parquet/JSON 即可。

> 作为 I/O 和未来规模化参考，暂不作为核心依赖。

### 5.2 RLDS 与 Open X-Embodiment：跨数据集统一的真实先例

- [google-research/rlds](https://github.com/google-research/rlds)
- [google-deepmind/open_x_embodiment](https://github.com/google-deepmind/open_x_embodiment)

RLDS 的 Episode/Step 抽象和 Open X 的多机构数据 standardization 证明：跨来源统一访问是行业真实问题，但每个数据集仍需要标准化转换，action/state 的物理语义也不会因为字段同名自动一致。

取舍：

- 借鉴 Episode/Step、is_first/is_last/is_terminal 和数据集专属 standardization；
- RLDS 仓库已归档且依赖 TensorFlow 生态，MVP 不作为主内部格式；
- 后续用一个公开 RLDS 数据做 Reader 扩展即可。

### 5.3 DROID：raw、处理后数据和训练格式分层

- [droid-dataset/droid](https://github.com/droid-dataset/droid)
- [droid-dataset/droid_policy_learning](https://github.com/droid-dataset/droid_policy_learning)

DROID 的公开资料体现了：

- raw 采集数据和处理后的训练数据可以并存；
- Episode 既有 HDF5 轨迹，也有多相机视频和 metadata；
- 后续可转换为 RLDS 并进入策略训练；
- 数据加载、过滤和训练是不同阶段。

取舍：

> 用其公开字段和小样例验证 HDF5 Profile 与“原始/加工/训练就绪”分层，不下载整个大型数据集。

### 5.4 UMI：人类示教不等于普通视频

仓库：[real-stanford/universal_manipulation_interface](https://github.com/real-stanford/universal_manipulation_interface)

UMI 包含 GoPro、人类手持接口、SLAM、轨迹处理、标定、Zarr 数据和训练链路。它说明人类示教要成为机器人策略数据，需要远多于“看视频打标签”的几何与动作处理。

取舍：

- 借鉴数据阶段和 Zarr 组织；
- 不复制其硬件、SLAM、Docker 和策略训练环境；
- 将 UMI/Zarr Reader 放在 MVP 之后。

### 5.5 GR00T、Galaxea 与 AgiBot：同为机器人数据，语义仍不同

- [NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)
- [OpenGalaxea/GalaxeaVLA](https://github.com/OpenGalaxea/GalaxeaVLA)
- [OpenDriveLab/Agibot-World](https://github.com/OpenDriveLab/Agibot-World)

代表性差异：

- GR00T 使用自己的 LeRobot flavor，并增加 `meta/modality.json` 和 embodiment tag；
- Galaxea 基于 LeRobot v2.1，但公开样例包含头部、头部右侧、左右腕部等四路相机和自己的 state/action 字段；
- AgiBotWorld 有自己的大规模数据组织，并有社区到 LeRobot 的转换器。

这正好支持 EDCA 的 Reader/Profile 拆分：

- LeRobot Reader 处理公共容器；
- Dataset Profile 说明相机角色、字段含义、维度、本体和单位；
- 目标模型 Export Profile 再判断哪些字段可用于特定训练管线。

取舍：

> Galaxea 是 MVP Profile 契约测试的好候选；AgiBot 和 GR00T 用于映射设计参考，不在首版下载和训练大数据。

## 6. P2：组件级参考

| 项目 | 可复用能力 | EDCA 决定 |
| --- | --- | --- |
| [Rerun](https://github.com/rerun-io/rerun) | 多相机视频、时序信号、轨迹与标注可视化 | 优先尝试复用，不自研复杂时间线 |
| [MCAP](https://github.com/foxglove/mcap) | 与消息编码解耦的机器人日志容器 | 后续 Reader；不作为 MVP 内部格式 |
| [Datumaro](https://github.com/open-edge-platform/datumaro) | CV 数据 Reader/Writer/Converter 插件架构 | 借鉴插件治理；不直接套用其 CV Schema |
| [CVAT](https://github.com/cvat-ai/cvat) | 图像/视频标注与任务工作流 | 多人生产阶段再评估 |
| [FiftyOne](https://github.com/voxel51/fiftyone) | 数据集浏览、过滤、质量分析 | 评测与分析参考，MVP 不部署完整平台 |
| [Label Studio](https://github.com/HumanSignal/label-studio) | 通用标注配置与人工任务 | 如果 Streamlit 复核不足再接入 |
| [LangGraph](https://github.com/langchain-ai/langgraph) | 状态图、持久化、Human-in-the-loop | 候选 Agent 编排；领域工具保持框架无关 |
| [SAM 2](https://github.com/facebookresearch/sam2) | 视频目标分割与传播 | 只有业务确认需要 Mask 时启用 |
| [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) | 开放词汇检测 | 目标框作为可选 Agent 工具 |
| [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) | 开源多图/视频理解 | VLM 候选，不与工作流硬绑定 |

## 7. Build vs. Reuse 决策矩阵

| 能力 | 决定 | 原因 |
| --- | --- | --- |
| FFmpeg 探测、转码、抽帧 | 直接复用 FFmpeg/ffprobe | 媒体底层没有自研价值 |
| LeRobot v3 读取与写出 | 优先调用官方库 | 避免手写不断变化的 shard/metadata 细节 |
| CanonicalEpisode | 自研小型领域模型 | 必须表达 capability、provenance、标签来源和人工修改 |
| Format Reader 接口与 Registry | 自研最小接口，借鉴 Forge | 要支持 EDCA Profile 与错误模型；避免复制 Forge 全部功能 |
| Vendor/Dataset Profile | 自研 | 这是供应商解耦的核心业务能力 |
| 公共格式 Reader | 先评估包装 Forge；必要时自研少量 | Spike 后决定，避免重复造轮子 |
| 质量指标 | 复用算法思想，自研统一 Issue/证据接口 | 阈值和解释必须适配公司场景 |
| 标签本体与复核流程 | 自研小型版本，借鉴 RoboInter | 当前只需任务、阶段、结果和异常 |
| 视频时间线 | 优先 Rerun；复核表单用 Streamlit | 不投入复杂前端 |
| Agent 状态编排 | LangGraph 或显式状态机 | 用真实分支、恢复和人工暂停体现价值 |
| VLM、检测、分割模型 | 统一协议下可插拔 | 模型会变化，项目价值在流程和评测 |
| 分布式任务平台 | MVP 不做 | 单机 PoC 没有真实需求 |

## 8. EDCA 相对开源项目的自主贡献

为了避免项目变成“开源仓库拼装”，代码和演示必须明确包含以下自主产出：

1. 能表达单/多视角、纯视频、机器人轨迹和能力缺口的 `CanonicalEpisode`；
2. Reader 与 Profile 分离，Profile 有版本、来源、字段映射和契约测试；
3. C0～C4 能力分级与训练就绪拒绝逻辑；
4. 每条质量问题包含指标、阈值、时间范围、证据和规则版本；
5. Agent 根据 capability、质检结果和目标任务动态选择工具；
6. VLM 输出必须经过 Schema、时间覆盖和跨视角一致性校验；
7. 低置信度、冲突和异常自动创建人工复核任务；
8. 保存模型原始结果、人工修改、运行轨迹和最终导出；
9. 用固定金标集报告接入、质检、路由、语义和人工修改率。

这些内容既贴合公司的真实需求，也能在面试中区分“调用了开源库”和“设计并实现了业务系统”。

## 9. 开发前兼容性 Spike

正式写 EDCA 业务代码前，先完成一个 3～4 天的技术 Spike。

### 9.1 样例准备

准备三类最小 fixture：

1. 自建 Generic 多视角包：3 个短 MP4 + `task.json`；
2. 一个体量受控的 LeRobot v3 Episode；
3. 一个公开 Schema 的 HDF5 轨迹样例，或按公开 Schema 生成的最小可验证 fixture。

所有 fixture 必须说明是公开、脱敏还是合成，禁止把公司原始数据提交到公开仓库。

### 9.2 Forge 试跑

在固定 commit 上验证：

- 是否能识别选定 LeRobot/HDF5 样例；
- `inspect` 输出是否保留所需 feature；
- `quality` 哪些指标可直接运行；
- Reader 能否逐 Episode 迭代；
- 转换后能否由官方 LeRobot 重新打开；
- 可选依赖、错误信息和许可证是否满足项目要求。

产出 `ADR-001-forge-adoption.md`，从以下方案中选择：

- A：直接作为底层依赖；
- B：只包装部分 Reader/quality；
- C：只借鉴设计并实现更小接口。

### 9.3 Any4LeRobot 对照

选择一个来源转换器，记录：

- 原始目录和 Episode 的发现规则；
- source field -> LeRobot feature 的映射；
- fps、task、robot type 和相机角色从哪里得到；
- 哪些转换是无损映射，哪些是重采样或语义变换；
- 缺少字段时项目是拒绝、默认还是跳过。

这份结果直接转成 EDCA Profile 的契约测试。

### 9.4 RoboInter Schema 对照

不需要先部署其完整 Qt + Flask + SAM2 环境。先完成：

- 阅读语言标注样例和时间片段结构；
- 从十余类标签中选择 EDCA MVP 的 4～6 类；
- 定义预标注、人工修改、困难样本和最终批准状态；
- 选 5 个短视频人工从零标注，作为预标注耗时基线。

### 9.5 Spike 退出条件

以下问题有明确答案后才进入正式开发：

- CanonicalEpisode 是否自研；
- Forge 是依赖、包装还是参考；
- LeRobot 支持 v3 only，还是同时读 v2.1；
- HDF5 是否进入 MVP；
- 第一版 Profile 和公开 fixture 是什么；
- 质检指标哪些复用、哪些重写；
- 第一版语义标签和人工基线是什么。

## 10. 推荐的代码阅读顺序

如果时间有限，按以下顺序阅读：

1. Forge `docs/architecture.md`、`core/models.py`、`core/protocols.py`、`formats/registry.py`；
2. Forge 的 `lerobot_v3`、`hdf5` 与 `quality`；
3. Any4LeRobot `generic_converter`，再选 AgiBot 或 RoboMIND 转换器；
4. LeRobot v3 数据集设计和一个官方 porting 脚本；
5. RoboInterTools 的语言标注与 SAM2 多轮流程；
6. Episode Scoring Toolkit 的 scores、corrupt 和 evaluation；
7. Rerun 的 LeRobot/机器人时序可视化样例；
8. LangGraph 的 persistence、interrupt 和 Human-in-the-loop 文档。

## 11. 暂不采用的方向

以下不是“项目不好”，而是与当前 PoC 不匹配：

- 不把 RLDS/TensorFlow 作为内部主格式；
- 不把 Robo-DM `.vla` 作为内部唯一存储；
- 不复制 UMI 的 SLAM、硬件和训练环境；
- 不部署完整 CVAT/FiftyOne/Label Studio 集群；
- 不在 MVP 中训练 VLA、GR00T 或机器人策略；
- 不为了展示模型数量同时部署多个 VLM、检测和分割模型；
- 不实现所有 Forge/Any4LeRobot 已经覆盖的格式；
- 不自动猜测未知 action/state 的物理含义；
- 不接入未授权的 DM3 私有接口。

## 12. 开源许可证与数据合规

开发时必须把“可以阅读”与“可以复制/分发”分开：

- 每次引入代码前检查仓库当前 commit 的 LICENSE；
- 在第三方清单中记录仓库、commit、许可证、用途和是否修改；
- 优先通过依赖或适配层调用，避免无来源复制代码；
- 示例数据也有单独许可证，不能因为代码开源就默认数据可商用；
- 公司视频不得上传 GitHub、Hugging Face 或公共模型 API；
- DM3/RoboPocket 数据只能通过公司授权的导出路径使用；
- 文档、简历和面试必须区分“借鉴开源”“调用开源”和“自主实现”。

## 13. 最终采用清单

### 直接进入第一阶段评估

- Forge；
- Any4LeRobot；
- RoboInter；
- LeRobot；
- LeRobot Episode Scoring Toolkit；
- Rerun；
- LangGraph。

### 作为格式和数据设计参考

- Robo-DM；
- RLDS；
- Open X-Embodiment；
- DROID；
- UMI；
- Isaac-GR00T；
- GalaxeaVLA；
- AgiBot-World；
- Datumaro；
- MCAP。

### 仅在需求触发时引入

- CVAT、FiftyOne、Label Studio；
- SAM 2、Grounding DINO；
- Qwen3-VL 或其他本地 VLM；
- DVC、分布式任务队列和对象存储。

---

## 结论

开源社区已经把“格式转换、质量指标、时间线、基础标注工具”做到了相当程度。EDCA 不需要证明自己能重写这些基础设施，而要证明能把它们组织成符合真实公司场景的系统：

> 合法数据接入 → Reader/Profile 语义解耦 → CanonicalEpisode → 可解释质检与能力分级 → Agent 预标注 → 人工确认 → 按能力导出与评测。

开发阶段应始终用两个问题约束范围：

1. 这项能力是否已经有成熟开源实现可以复用或借鉴？
2. 这项自主实现是否直接服务“跨来源数据治理 + Agent 预标注”的项目主线？

只有两个问题都回答清楚，代码量才会转化为可信的项目价值。
