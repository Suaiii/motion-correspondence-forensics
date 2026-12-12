# 视频生成取证研究工作区

恢复时只读 [BRIEF](research/projects/motion-forensics/BRIEF.md) 和 [STATE](research/projects/motion-forensics/STATE.md)，再按当前任务打开证据。`STATE.md` 是当前状态的唯一入口；[WORK_PLAN](research-plan/WORK_PLAN.md) 只记录已采用的行动，不与状态重复维护。无需默认加载旧 DAG、DEVLOG 全文、角色文件或框架模板。

- 用户最新指令优先。旧会话 ID、Windows 路径、服务器端点和持续派发授权均已退出当前入口；历史文件不能自行恢复任务或提醒。
- 隔离实验或并行开发可按需使用 worktree。在本机用 `git worktree add` 创建到 `~/.codex/worktrees/<任务名>/<仓库名>/` 并关联会话，同时在 `~/Research/worktrees/<任务名>/` 建立指向该工作树的目录链接，日常从 Research 访问。复用已有工作树，不另复制仓库。
- 跨会话交接给出分支、提交和仓库相对路径。本机入口 `~/Research/worktrees/r016-snn-temporal/` 仅供本机使用。若链接不可读，先用 `git worktree list` 核对；异机或受限工作区从远端分支读取已提交内容，无需切换工作树。未提交文件不随分支共享。
- R-016 进展：`git fetch origin r016/snn-temporal-diagnostics` 后运行 `git show FETCH_HEAD:research/projects/motion-forensics/STATE.md`。主线状态用 `git show origin/master:research/STATE.md`。
- 普通实现自行推进。研究方向、关键证据冲突或新增资源投入给出明确推荐、竞争解释及能区分它们的下一步；不自动扩张队列。
- 关键判断先给明确倾向与行动结论，再给最强依据、置信程度及会改变判断的具体证据。不得反复用双向保留或追加免责声明代替取舍；不迎合用户猜测，不把主观把握写成统计概率。修正旧判断时明确撤回哪一句、依据是什么、行动如何改变。
- 异常高分或重大发现，先核查本方数据组装、标签/样本关联、划分与实际模型预处理，再归因公共基准或提出研究转向。原始文件探针、模型输入探针、实际检测器依赖是三个不同命题，禁止混推。
- 区分事实、解释和预测；引用实际版本与原始产物。实验完成、软件检查通过和科学门槛通过分别记录。失败可以结束任务，不能释放依赖成功的分支。
- 已暴露的数据只作开发证据；最终集在方法和协议冻结后使用。原生 PTS/time_base 必须实际核实，归档时间戳不自动算作原生证据。正式科学复核须独立于主实现者。
- 历史累计预算上限为 6000 元、180 GPU 小时，已用与余额未知；不是购买授权。大视频、解压、特征和训练默认留服务器，本地保留紧凑证据；不保存凭据。
- 修改共享状态前重读并检查并发变化。阶段结束更新 STATE；关键决策才写记录，不复制聊天。

旧规则、计划和 116 项任务已逐字归档，见 [清理记录](research/projects/motion-forensics/records/R-002-context-reset-20261018.md)。旧实验和证据保留原路径，按需读取。

## 当前服务器执行入口（2026-12-09）

- 主服务器：ssh -p 48643 root@connect.westb.seetacloud.com；项目 /root/autodl-tmp/cvpr27。
- 本地项目：/Users/apple/Research/CVPR2027/motion-correspondence-forensics。
- 用户已授权保存和使用登录信息。本机凭据文件为 ../.server-access.local.json（权限600）；只用于认证，不输出、不提交、不上传。跨机器执行须使用各自凭据配置。
- 同步代码和报告时保留云端实验版本，不自动覆盖正在使用的目录；完整数据、权重和预测留云端。
