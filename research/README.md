# 研究工作入口

本目录只服务当前视频取证项目。日常从下面三个入口找文件，无需进入多项目框架。

| 要找什么 | 打开哪里 |
|---|---|
| 当前目标与研究约定 | [BRIEF.md](BRIEF.md) |
| 现在做到哪、什么尚未成立 | [STATE.md](STATE.md) |
| 当前方案、结果、数据与代码证据 | [records/](records/README.md) |

当前实验讨论直接看 [12/09 SNN 主干与时序判决修订](records/R-016-snn-robustness-plan-20261127/EXPERIMENT_REVISION_20261209.md)；已完成的 N3 训练看 [训练结果](records/R-016-snn-robustness-plan-20261127/TRAINING_20261201.md)。讨论稿不等于已开跑。

```text
research/
├── README.md       # 找文件的入口
├── BRIEF.md        # 当前研究目标
├── STATE.md        # 当前状态摘要
├── AGENTS.md       # 工作约定
├── records/        # 当前主线 R-016、近期同步 R-017/R-018
└── archive/        # 早期 R-001～R-015、旧状态、通用框架
```

[工作计划](../research-plan/WORK_PLAN.md)、[研究代码](../research-code/)、[参考论文](../references/README.md)各保留一份。完整视频、模型与预测仍在服务器，记录中保留路径和校验信息。

## 引用与维护

- 引用实验时用“记录编号 + 具体文件”，例如 **R-016 / TRAINING_20261201.md**；引用固定结论时使用 GitHub 提交永久链接。不要把会持续更新的 STATE 当成固定实验依据。
- 新进展更新 STATE；同一实验的修订写入所属记录，日期和讨论/执行/复核身份明确。不再为每次对话复制计划和状态。
- 旧方案保留用于追溯，不出现在当前行动列表。全部早期记录见 [archive/](archive/README.md)。
- 2026-12-10 去掉了 `projects/motion-forensics/` 包装层；旧路径对应见 [迁移映射](archive/layout-20261210/PATH_MAP.json)。历史回执中的路径仍代表原运行位置。
