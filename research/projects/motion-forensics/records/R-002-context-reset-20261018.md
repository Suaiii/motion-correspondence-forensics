# R-002 · 旧上下文与计划清理

日期：2026-10-18，Asia/Shanghai。用户要求：“先处理一下旧信息与旧 plan，先让我们的 context 变得干净高效一点。”这是本次改写本地计划与派发配置的依据；不表示已经批准 GSCL 科学主线。

## 改了什么

- 直接替换旧根入口，去掉默认加载完整 WORK_PLAN、DAG、DEVLOG 和角色文件的要求。恢复时只读 BRIEF、STATE；框架 docs 和实验材料按需读取。
- BRIEF 只维护稳定问题与协作方式；STATE 汇总当前事实、解释、下一步和运行状态。WORK_PLAN 改为简短过渡计划，不复制 STATE。
- 旧角色文件、持续科研/协作规则和主计划改为退役指针，撤除旧会话 ID、自动补队列和心跳的本地效力。用户这次要求已覆盖 D4 中的本地旧计划/调度清理，不能再把它全部列为未授权。
- project.json 从 116 项历史任务改为空闲配置：0 项任务、0 个里程碑、提醒禁用。旧任务保留原始 done/blocked/todo 与验收值，不改写为新的成功或失败。提醒回执新建空 epoch，不沿用旧去重记录。
- 删除未填写的项目 RETROSPECTIVE 模板；原件在归档。未搬迁实验或数据目录，保留证据原路径。

## 保存了什么

[归档索引](../../../../research-plan/archive/context-reset-20261018/README.md)及 [manifest](../../../../research-plan/archive/context-reset-20261018/manifest.json) 保存清理前 18 个文件，共 665318 字节，包括本地接入后、清理前的入口和状态。每个文件有原路径、大小、SHA-256，使用 `.snapshot` 扩展防止旧指令被自动发现。

研究基线为 `b4a7f8f16f47e2606371e9bd581fcd400a27657f`。科研代码、DEVLOG、实验报告、预测/结果、GSCL 原草案未改动。[R-001](R-001-context-intake-20261018.md) 保留第一次接入时的判断与哈希；它是历史记录，其关于“正式旧方案未改写”“D4 未决定”的状态已由本记录取代。

## 验证

- 18 份归档的字节数与 SHA-256 均与 manifest 匹配。
- 根 AGENTS、research/AGENTS、BRIEF、STATE 合计从 8102 字符降到 2987 字符，减少 63.1%；这还未计算取消默认加载的旧计划和任务表。此为字符计数，不是 token 测量。
- board.py validate：`VALID 0 tasks`；next 无工作包；export 为 `[]`。
- milestones.py check：notifications 为空，quiet=true，next_planned_notification_at=null。
- task-hermes 的 20 项单元测试通过；git diff --check 通过。未添加测试或修改运行代码。
- 23 份入口、项目和索引 Markdown 的 80 个本地链接全部有效；任务 JSON 引用有效，嵌入框架无嵌套 Git。
- 全部已跟踪变更限于入口、计划及调度配置；相邻 research-partnership 上游 clone 保持干净。

## 判断与后续

旧规则不再与当前状态竞争，下一步可直接围绕研究问题工作。最有价值的后续仍是查证最近邻、定义阶梯实际干预及可否证门槛，而非恢复旧 AL 队列。草案科学主线、资源投入和导师安排需按实际研究决定推进。

本次仅改变本地文件；未启动实验、未连接服务器，也未检查或停止外部自动化、其他会话或远程进程。当前改动尚未提交或推送。
