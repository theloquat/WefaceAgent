# ADR-0001：阶段一开源组件采用决策

> 状态：Accepted  
> 日期：2026-07-26  
> 决策范围：Forge、Any4LeRobot 与 EDCA 接入底座的关系

## 背景

EDCA 需要读取多种机器人数据，但项目目标不是重新实现企业级数据平台。阶段一必须回答：

1. 是否直接以 Forge 作为核心运行时；
2. 是否基于 Any4LeRobot 建立转换管线；
3. 哪些能力应复用成熟库，哪些能力必须由 EDCA 自己表达。

本次检查使用固定源码版本：

| 项目 | Commit |
| --- | --- |
| Forge | `29e1df0bf0ff4dbd21f39cf7b59d6cd97620f2be` |
| Any4LeRobot | `69373154e763b5c9204241d2d67e0195be439e29` |

源码只下载到临时目录，没有复制进 EDCA。

## 实测证据

### Forge

使用 Python 3.12 对 Forge 的核心模型、Registry 和 HDF5 测试进行试跑：

```text
50 passed, 1 skipped
```

说明以下设计具备较好参考价值：

- Canonical Episode/Frame；
- Reader/Writer Protocol；
- 显式 Registry 和检测优先级；
- Lazy loading；
- HDF5/LeRobot 等格式模块隔离；
- 质量模块和格式模块解耦。

继续安装 PyArrow、PyAV、Pandas 后运行 LeRobot v3 Writer/Roundtrip 测试：

```text
11 passed, 1 failed
```

发现两个集成风险：

1. LeRobot Writer 实际使用 Pandas，但 `lerobot` optional dependencies 未声明 Pandas；
2. 一项测试期望多个 Episode 同处一个 metadata parquet，而当前 Writer 实现按 Episode 独立 chunk，测试与实现不一致。

这并不否定 Forge，而是说明其当前版本仍处 Alpha 和快速演进阶段，不适合成为实习生 PoC 的强耦合核心。

### Any4LeRobot

其 `generic_converter` 清楚地拆分：

- 通用执行、并行、临时数据集和聚合；
- 数据集专属的任务发现、字段映射和 Episode 生成。

但当前通用管线：

- 强依赖 LeRobot 与 DataTrove；
- 聚合阶段会临时替换 LeRobot aggregate 模块中的函数；
- 会删除并重建临时/目标输出目录；
- 仓库没有发现对应的通用转换单元测试目录。

它非常适合做真实来源字段映射参考，但不适合直接成为 EDCA 的接入运行时。

## 决策

### 采用

- 使用 PyArrow 读取 LeRobot v3 的 Parquet metadata；
- 使用 FFmpeg/ffprobe 作为后续媒体探测底层；
- 使用 Pydantic + JSON Schema 固化 EDCA 领域协议；
- 借鉴 Forge 的 Protocol、Registry、metadata-first 和 lazy 思想；
- 借鉴 Any4LeRobot 的“通用执行机制与来源映射分离”。

### 自主实现

- `CanonicalEpisode`：增加 capability、provenance、标签来源和问题信息；
- `FormatReader + DatasetProfile`：物理格式与厂商语义分离；
- Profile 契约测试；
- C0～C4 能力门禁；
- 可解释 Issue 与后续 Agent 工具协议。

### 暂不采用

- 不把 Forge 加入 EDCA 正式依赖；
- 不把 Any4LeRobot 加入正式依赖；
- 不复制两者源码；
- 不在阶段一实现它们覆盖的所有格式；
- 不把 LeRobot 作为 EDCA 唯一内部 Schema。

## 后果

正面影响：

- EDCA 运行时依赖小，接口和错误边界可控；
- 项目自主贡献清楚，不是给 Forge 套 UI；
- 后续仍可通过包装器接入 Forge Reader；
- Profile 可以表达供应商字段语义，这是现有两项目没有解决的业务层。

代价：

- EDCA 需要维护自己的两个小型 Reader；
- LeRobot 版本变化需要契约测试；
- 阶段四导出时仍需用官方 LeRobot loader 做 reopen 验证。

## 重新评估条件

出现以下情况时重新评估 Forge：

- Forge 发布稳定版本且 LeRobot upstream validity 全部通过；
- EDCA 需要三种以上 Forge 已稳定支持的格式；
- 自研 Reader 的维护成本明显超过包装成本；
- Forge 能保留 EDCA 所需 capability/provenance，而不需要大规模侵入修改。

