# 阶段一报告：数据底座与首批接入

> 状态：Completed  
> 完成日期：2026-07-26  
> 阶段目标：开源兼容性 Spike、项目骨架、CanonicalEpisode、Reader/Profile 和首批数据接入

## 1. 阶段结论

阶段一已经形成可运行闭环：

```text
本地数据目录
  -> 自动检测 Format Reader
  -> YAML Dataset Profile 映射语义
  -> CanonicalEpisode
  -> SHA-256 与来源记录
  -> Dataset Manifest / Episode Manifest
```

相同的 `edca import` 命令已验证两类结构明显不同的数据：

1. 三视角 MP4 + `task.json`；
2. LeRobot v3 metadata + Parquet + MP4。

这证明当前架构不依赖“三个固定文件名”或 LeRobot 单一格式。

## 2. 已完成内容

### 2.1 项目工程

- Python 3.11/3.12 包结构和 `pyproject.toml`；
- 可编辑安装与 `edca` 命令；
- Pytest 和 Ruff；
- 合规 `.gitignore`；
- README 和演示命令。

### 2.2 领域协议

- `CanonicalEpisode`；
- `DatasetManifest`；
- Source、Task、Embodiment、Stream、Issue、Provenance；
- C0～C4 能力等级与 Gate 状态；
- Pydantic 强校验；
- 自动导出的 JSON Schema。

Schema 文件：

- `schemas/canonical_episode.schema.json`；
- `schemas/dataset_manifest.schema.json`。

### 2.3 Reader/Profile

已实现：

- `GenericMediaReader`：读取 Episode 目录中的 MP4/MOV/MKV 等视频和 `task.json`；
- `LeRobotV3Reader`：读取 `meta/info.json`、Episode Parquet、task 和视频/信号 shard；
- `ReaderRegistry`：自动检测物理格式，歧义时拒绝猜测；
- `YamlDatasetProfile`：映射相机角色、state/action、任务和本体；
- 未映射 stream 的 preserve/drop/error 策略；
- 必需 stream 缺失时生成结构化 Issue。

内置 Profile：

- `generic_multiview_demo`；
- `lerobot_standard_v3`。

### 2.4 CLI

```text
edca readers
edca profiles
edca detect
edca inspect
edca import
```

`inspect` 不计算大文件哈希，适合先查看；`import` 默认生成 SHA-256，可用显式参数跳过。

### 2.5 演示数据

`scripts/generate_demo_data.py` 生成完全合成的数据：

- Generic：三路 320×240、15 FPS、2 秒 MP4；
- LeRobot v3：一条 30 帧 Episode、一个视频、7 维 state、7 维 action 和 timestamp。

不包含任何公司或供应商数据。

## 3. 验收结果

### 3.1 自动化测试

```text
13 passed
```

覆盖：

- Canonical stream 唯一性；
- JSON Schema 与 Pydantic 模型一致；
- Generic Reader 扫描；
- Profile 字段映射；
- SHA-256；
- 必需视角缺失；
- Manifest 原子写入；
- LeRobot v3 Episode 边界；
- state/action/timestamp 映射；
- LeRobot metadata 路径越界防护；
- Reader/Profile 不匹配拒绝；
- CLI detect/import。

### 3.2 静态检查

```text
All checks passed!
```

检查范围：`src/`、`tests/`、`scripts/`。

### 3.3 两类真实结构的统一结果

Generic：

```text
3 streams
rgb_video
human_demonstration
C0_REGISTERED
3 source checksums
```

LeRobot v3：

```text
4 streams
rgb_video + state + action + timestamp
robot_demonstration
30 frames / 2 seconds
C0_REGISTERED
2 unique file checksums
```

两者都停在 C0 是有意设计：阶段二完成确定性质检后才能进入 C1，不能因为文件可读就提前宣称质量合格或训练就绪。

## 4. 开源 Spike 结果

详细决策见 [ADR-0001](./adr/0001-open-source-adoption.md)。

- Forge 核心/HDF5：`50 passed, 1 skipped`；
- Forge LeRobot v3 Writer/Roundtrip：补齐依赖后 `11 passed, 1 failed`；
- 决定借鉴其 Reader/Registry 思想，当前不强绑定；
- Any4LeRobot 作为真实字段映射参考，不作为运行时依赖。

## 5. 当前限制

- 只读取 LeRobot v3，尚未读取 v2.1；
- 尚未实现 HDF5 第三类 Reader；
- 阶段一不做视频质量判断；
- 只登记 state/action 的存在，尚未证明其单位、坐标系和同步可靠；
- 没有 DM3 正式样例，因此不能声称适配 DM3；
- 尚未接入 VLM、Agent 和人工复核。

这些限制符合阶段边界，不是隐藏缺陷。

## 6. 项目进度

| 内容 | 状态 |
| --- | --- |
| 需求、方案、开源调研 | 完成 |
| 阶段一：数据底座与接入 | 完成 |
| 阶段二：质检与能力分级 | 未开始 |
| 阶段三：预标注 Agent 与复核 | 未开始 |
| 阶段四：导出、评测和交付 | 未开始 |

按完整项目工作量估算，当前约完成 **35%**。

## 7. 下一阶段

阶段二将实现：

- ffprobe 媒体元数据和完整解码检查；
- 模糊、曝光、黑屏、冻结/重复帧；
- 多视角时长、帧率和容器级一致性；
- Parquet state/action/timestamp 基础完整性；
- 结构化 `QualityReport`、证据和规则版本；
- C0 -> C1 能力升级及正确阻断；
- 人工注入异常的 Precision/Recall 基线。
