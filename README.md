# Motion Correspondence Forensics · 视频取证研究

面向**未知生成器泛化与传播退化鲁棒性**的视频取证研究工作区。研究路线从时间特征、局部对应与SNN探索，转向数据证据、强基线和可证伪机制。

**研究状态快照：2026-10-16（北京时间）；云端实例复核更新：2026-11-23。当前处于M1数据/协议/基线建设，以及M2机制诊断阶段；尚无通过科学验收的新检测方法。**

本页汇总项目背景、目标、研究历史、实际测试、数据资产、基线状态、协作进度、云端读取方式、学习资料及后续路线。它是带日期的研究状态快照，不能用作实时运行或计费证明。

### 快速导航

- [结论](#1-一页结论) · [背景与目标](#2-背景目标与需要回答的问题) · [研究阶段](#3-整个研究走到哪一步)
- [历程](#4-研究历程与关键转折) · [测试成果](#5-已有哪些测试成果分别能说明什么) · [数据证据](#6-数据资产有多少能用到什么程度)
- [强基线](#7-强基线到底跑到哪里) · [窗口与预算](#8-窗口任务表与资源状态) · [下一步](#9-下一步最有价值的工作)
- [云端数据使用](#10-云端实例与数据读取) · [资料地图](#11-资料地图与任务快照) · [论文学习](#12-基础知识与论文学习) · [可复现要求](#13-复现与更新约定)

### 随本页发布的轻量资料

- [171项任务状态快照](docs/project-status-20261016/TASKS.csv)：从本地2026-10-05主DAG导出；10月9日后V1交付的差异见正文。
- [本地资料目录统计](docs/project-status-20261016/MATERIAL_CATALOG_SUMMARY.json)：17,611项本地文件的分类计数及原始索引SHA。
- [证据来源与核验范围](docs/project-status-20261016/EVIDENCE_SUMMARY.json)：关键来源路径、SHA256、快照范围和当前限制。
- [云端只读核验（2026-11-23）](docs/project-status-20261016/CLOUD_READONLY_CHECK_20261123.json)：当前实例的数据入口、索引哈希、记录数与资源观测。
- [云端只读核验（2026-10-16）](docs/project-status-20261016/CLOUD_READONLY_CHECK.json)：上一实例快照，保留用于比较。

原视频、模型权重、特征和第三方论文PDF不随这次文档发布上传。下列本地资产数量不代表GitHub已经收录全部资产。

## 1. 一页结论

**项目目标明确，但尚未得到通过科学验收的新方法。当前正在补齐 M1 的数据证据、评测协议与强基线；M2 已做过大量机制探索并得到多项否定结果，尚未进入有可靠支撑的 M3 新方法阶段。**

已有的实质成果是：发现并纠正时间采样、来源和祖先泄漏风险；形成可查询的数据清单、受控传播处理和独立回放；明确否证若干算法方向；准备了部分强基线输入与运行代码。当前缺少的是：完整数据证据包通过、可靠强基线分数、跨生成器与跨来源泛化结果，以及新机制超过这些基线的证据。

2026-10-16窗口快照中，五个既有窗口均未显示新的运行回合。A/B/D 最后回合因模型容量不足失败；C 已结束并封存 D3 初始化失败；学习窗口已完成。当天14:59北京时间已连通新云端实例，确认数据入口与索引可读，未见GPU计算进程；账单与计费状态未核验。

## 2. 背景、目标与需要回答的问题

### 2.1 为什么做这个项目

生成视频检测容易学习到与真实生成机制无关的差异，例如数据来源、分辨率、编码器、帧率和采样间隔。若真实视频与生成视频来自不同采集流程，分类分数很高也可能主要反映这些差异。转码、缩放、重采样以及未见生成器会进一步检验这种检测能力是否可迁移。

本项目从 SNN、局部对应与时间响应等方向出发，逐步转向“先建立可信数据与对照，再验证可证伪机制”。SNN 是可选技术路线；是否具有可靠的泛化能力才是研究目标。

### 2.2 目标分层

| 层次 | 目标 | 当前状态 |
|---|---|---|
| 研究问题 | 未知生成器与传播退化下的纯视觉视频取证 | 明确 |
| 数据基础 | 至少3个真实来源族、4个生成器族、T2V/I2V、整族生成器留出、祖先不重叠、逐样本来源链、原生整数PTS/time_base、传播对照 | 局部完成，完整验收未通过 |
| 参照系 | 原生尺度、压缩域motion/residual、D3、ReStraV、时间过度连贯等强基线 | 有输入、代码和局部验证；完整成绩未形成 |
| 方法贡献 | 一个有反例检验、优于强基线且能跨分布迁移的检测机制 | 尚无通过候选 |
| 学术产出 | 证据充分时冲刺CVPR 2027一作投稿；不足允许延期 | 研究目标，非已获论文成果 |

音视频联合检测单列分支。AV 数据或结果不能直接支持纯视觉结论。文献日程与投稿截止时间需在实际投稿前另核官方通知，本README不确认历史计划中的截止日期。

## 3. 整个研究走到哪一步

| 阶段 | 应交付的证据 | 当前判断 |
|---|---|---|
| M0：问题、资产与约束 | 可研究的问题、初始数据、资源与协作规则 | 已建立，资产持续扩展 |
| M1：协议、数据和基线 | 可信划分、来源/祖先/时间证据、强基线可复现成绩 | **当前主要瓶颈，尚未完成** |
| M2：机制探索与反例 | 机制定义、可证伪假设、混杂因素排除 | 已探索多轮；多个候选被否证，未产生可靠正结果 |
| M3：方法构建 | 有机制依据的模型与公平对照 | 尚未形成通过验收的方法 |
| M4：外部分布验证 | 未见生成器、真实来源及传播条件下泛化 | 尚无完整结果 |
| M5：独立复现与论文 | 独立科学复核、冻结最终测试、可复现论文证据 | 部分工程包已独立回放；方法/论文层尚未完成 |

这些阶段可以交错推进，不能以任务完成比例计算科研完成率。数据未通过仅阻塞依赖它的结论；独立的CPU反例、基线开发和来源补证仍有价值。

## 4. 研究历程与关键转折

| 时段 | 做了什么 | 结果与转折 |
|---|---|---|
| 早期时间特征研究 | DINO语义/时序特征、原生时间与匹配物理时间比较 | 发现采样间隔本身可成为极强侧信道，原始高分不能直接说明生成机制 |
| 9月中下旬 | 局部对应、可组合性、C/H-J/H-T、OR1/CET、可辨识性CPU反例与合同审计 | 多个机制解释被反例推翻；软件合同通过和机制成立必须分开 |
| 10月4日前后 | 同一122样本DINO张量上的SNN/LIF系列pilot与独立复核 | AL142五seed全部落后最强dense；审查确认近期批次高度同质 |
| 10月8日 | 云端视频资产扩容与QC、来源/祖先问题盘点 | 形成初始12,236文件记录，但仍有重复、损坏、时间与祖先缺口 |
| 10月9日 | A来源审计、B传播/时间、C强基线、D CPU反例、学习窗口并行交付 | 传播v2可回放；公开描述性清单可查询；42D机制被否证；D3首批无预测输出 |
| 10月9—10日后续回执 | 处理输入补证、独立复核、失败封存与调度去重 | 部分窗口容量错误阻塞；未形成完整强基线成绩 |
| 10月16日本次核对 | 重读证据及五窗口快照，整理全项目资料 | 未发现五窗口有更新的运行回合；本次仅整理，不启动实验 |

## 5. 已有哪些测试成果，分别能说明什么

### 5.1 时间匹配分析：找到了必须控制的混杂因素

历史计划/DEVLOG记录28,674条匹配时间任务，其中28,672成功、2条排除。原生时间差分AUROC在ModelScope/VC2为0.9183/0.8992；匹配物理时间后为0.8445/0.8628，相邻语义参照为0.8441/0.8556。历史时间元数据探针曾达到AUROC=1.0。

这支持“时间采样可能解释大量表面优势”的判断。匹配后的增益区间跨零，不能把原始高分当新检测机制成立。以上是既有开发结果，本次没有重跑，也不是当前扩展数据集的最终成绩。

### 5.2 AL142：五seed结果明确否定当前SNN候选

输入仅为61个exact pairs、122条样本和同一122×8×768 DINO张量。候选与每seed最强dense参照的差值如下。

| seed | 候选AUROC | 最强dense AUROC | 差值 |
|---|---:|---:|---:|
| 11 | 0.780864 | 0.873457 | −0.092593 |
| 23 | 0.524691 | 0.641975 | −0.117284 |
| 37 | 0.842593 | 0.861111 | −0.018519 |
| 53 | 0.601852 | 0.709877 | −0.108025 |
| 71 | 0.759259 | 0.768519 | −0.009259 |

均值差−0.069136；描述性paired 95%区间[−0.132827,−0.005445]；正seed为0/5。AL143独立复核确认no-go。这仅针对该候选与数据/协议，不能外推为所有SNN均无效。

当前决策：AL144不运行；冻结同一LIF/DINO/pair家族；AL146不放行。继续在同一张量换事件编码无法带来独立证据。

### 5.3 D窗口：42维“传播响应不可复制”主张已被反例推翻

6类低层统计×7个处理形成42维响应。12个fixture×4种历史形成48节点，但仅11种原生字节模式、37种节点字节模式。普通频率/内容统计实现即可复制全部响应，最大绝对误差3.920475055707584e−16；双方同为0训练参数、42维输出和7种变换。

因此当前42D的不可复制内生机制主张为NO-GO。静态H264等反例亦说明响应可被普通编码/采样因素解释。**没有验证真实分类效果，也没有否定所有传播响应研究方向。**

### 5.4 B传播v2：处理协议的工程证据成立，范围有限

48个开发输入产生336个处理输出。v1的108个时间包络失败被保留；修正后的v2接受独立回放：48/48输入、336/336输出核对，18/18重编码字节一致，18/18源PTS一致。v2有7个不同帧，4FPS，PTS跨度1.5秒，容器时长1.75秒。

这是受控传播与时间处理链的可回放证据。仅覆盖1个真实cohort与2个生成器，属于模拟处理，不能替代实际社交平台传播证据，也不能自动升级旧4,800个处理文件。

### 5.5 工程准备与科学结论应如何区分

源码锁定、模型权重准备、算术fixture、哈希/QC、元数据查询和进程退出都可作为工程成果。它们不产生检测准确率，也不证明泛化。当前主要新成果是排除错误解释、补齐数据基础和建立可执行接口，尚无可宣称的新方法性能突破。

## 6. 数据资产：有多少、能用到什么程度

### 6.1 四组数字属于不同口径

| 口径/版本 | 数量 | 含义与限制 |
|---|---:|---|
| 10月8日云端原始+扩展盘点 | 12,236文件记录 /11,836唯一SHA | 含派生版本；不等于独立原生视频 |
| A初始原生clean清单 | 7,436候选 /7,424基础clean通过 | QC通过不等于来源、祖先或生成模式通过 |
| A8统一引用清单 | 14,206引用 /13,734唯一SHA | 后续扩展和派生引用的总分母 |
| A10公开描述性可查询清单 | **8,870引用 /8,803唯一SHA** | 可筛选评测候选；未产生模型预测，真实祖先仍unknown |

不能把这些数字相加，也不能将唯一SHA当作独立祖先。压缩、裁剪、重采样会改变SHA，却可能来自同一个祖先视频。

### 6.2 来源与生成器情况

初始清单含Vript、DVF、AEGIS/YouTube、OpenVid等真实cohort名称；这尚不证明至少3个独立真实来源族。初始生成器标签包括OpenSora、Text2Video-Zero、Sora、Kling、Luma、Pika和Vidu，超过4种名称，但标签数量不足以证明逐样本模式、祖先和整族留出合格。

后续已补SVD 256样本、KoNViD、VISION等材料和来源线索。SVD具备cohort/member级关联，精确输入图/请求记录仍缺；其14帧10FPS、1.3秒原生跨度也不能直接套用1.5秒处理协议。Text2Video-Zero有1,003条精确prompt/member关联，Kling恢复97条prompt候选；这些补证没有自动关闭全部严格模式和祖先缺口。

VISION发布材料勘误为8设备/8品牌/24候选父键，不能称为24台设备。真实视频独有的数据子集用于来源/平台诊断时，不具备二分类AUROC定义。

### 6.3 当前已经发现并处理的风险

- 初始资产有400份OSN/WhatsApp字节重复、31项旧失败回执/父关系冲突，以及黑帧、帧数不足和解码异常。
- A初审得到7,463个已知字节+父关系组件、6,264个保守组件；真实独立祖先数仍未知。组件仅用于组织当前可观测关系，不能直接当独立性认证。
- 110个固定分层样本完成实时SHA和原生整数PTS/time_base复核；这与全量存档元数据覆盖不同。
- 后续近重复审查形成626个视觉风险对；独立回放覆盖375个媒体与626对关系。相似性风险不等于已经证明同祖先。
- A10采用404条风险暂缓闭包，其中244条从public移出，160条原已阻塞；public降至8,870/8,803。暂缓不等于已判定泄漏。
- 432个cohort cells中47个同时有真/假两类，其余385个为单类或空类；这些cell的二分类AUROC不能强行填数。
- 角色未被重命名，新增最终确认样本为0。已暴露开发池不能重新命名为最终测试集。

### 6.4 完整v1验收门

| 要求 | 当前证据 | 判断 |
|---|---|---|
| ≥3独立真实来源族 | 多cohort与新真实数据已有；源重叠/发布父链仍有疑问 | 未完成 |
| ≥4生成器族 | 标签覆盖已超过4；严格成员证明仍不齐 | 数量覆盖可见，完整证据未完成 |
| T2V与I2V | T2VZero/SVD/Kling等补证 | 严格逐样本模式链未整体通过 |
| 整族generator留出 | 角色与查询框架、元数据合同已有 | 需结合来源/祖先与实际运行验收 |
| 祖先不重叠 | 父关系、风险闭包、相似性筛查已有 | A12全部8,870行祖先状态仍unknown |
| 样本级provenance | SHA、member/prompt、云端路径和部分父链 | 输入/生成请求/精确祖先链仍缺 |
| 原生PTS/time_base | 全量存档字段、110实时抽查、部分处理回放 | 已有可靠子集；不能外推全部资产 |
| 传播处理对照 | v2固定小包独立回放通过 | 全来源/生成器、真实平台覆盖未完成 |

结论：可以使用合格子集做明确标注的公开描述性评测或CPU开发；**完整v1机制归因与最终确认资格仍未通过**。

## 7. 强基线到底跑到哪里

| 基线 | 已完成 | 尚缺 / 最近失败 |
|---|---|---|
| D3 | 作者来源、输入接口、资产准备与首批12条消费尝试 | 12条全在离线模型初始化阶段失败；encoder_calls=0、prediction=0；配置xclip与guard x-clip兼容问题，v2另有UnboundLocalError |
| ReStraV | 作者21D算术、33项源码pin、24×257×384完整CLS+patch输入约定、21-64-32-1分类头及隔离校准接口 | 有限fixture最大误差2.8421709430404007e−13；真实encoder、媒体、权重、训练、预测和校准调用均0 |
| 原生尺度 | 来源/配置与固定3条Native720 CPU准备回放 | 没有完整模型分数；3条数值一致不能代表全量输入合格 |
| 时间过度连贯 | 算术检查与接口准备 | 无实际CLIP特征与完整评测 |
| 压缩域motion/residual、STREAM相关 | 部分码流/MV接口调查与合同检查 | residual、引用帧及作者模型等缺口；不能以RGB差分/普通光流冒充完整实现 |

**目前没有这五条路线在当前统一评测集上的完整、可比较的AUROC成绩表。** D3是运行兼容性失败，不是算法效果被证伪。ReStraV属于开发完成一部分，未运行真实完整基线。历史小数据上的dense结果不能代替此表。

## 8. 窗口、任务表与资源状态

### 8.1 五个既有窗口：2026-10-16即时查询

| 窗口 | 最新回合 | 已交付 | 当前续接点 |
|---|---|---|---|
| A：来源祖先与验收 | failed；Selected model is at capacity | 初审、风险清单、公开manifest、A12输入生产 | 容量错误后未见新回合；祖先/模式/来源门未关闭 |
| B：传播与时间 | failed；同样容量错误 | 传播v2、模式补证、A12独立复核B10 | B10仍有dispatch日期不一致、资格有条件；未见新回合 |
| C：接续强基线 | completed；封存失败批次 | D3 12/12初始化失败，相关进程历史回执为终止 | 初始化/输入兼容性修复与有界运行；不是正在训练 |
| D：CPU反例 | failed；容量错误 | 42D否证、独立审查与ReStraV有限开发 | 保持42D关闭；未见新回合 |
| 学习窗口 | completed | 基础教材、论文导读、词汇表、第一课 | 教材已可使用；不属于实验运行 |

所有窗口快照为notLoaded，结合各自最后终止回合判断。notLoaded自身不证明服务器无进程。旧C因上下文超限已由上述新C替代，本README不重新派发。

### 8.2 主任务表有版本滞后

主表updated为2026-10-05T03:14:59+08:00：171任务；done 138、blocked 7、todo 19、ready 7、running/review 0。全表gate：pass 76、fail 57、not_evaluated 28、not_applicable 10。

76个pass主要是软件、数学或数据合同通过。57个fail是全表口径，不能全部计入138个done。任务包含设计、审计、修复和复核，不能解释为171个算法或“完成了81%的研究”。

10月9日V1工作使用独立dispatch与交付目录，尚未完整回写旧主DAG。例如AL144在旧表ready，但新科学决策明确不运行。因此本README同时保留原表和新交付事实，不以旧next_action自动启动实验。

### 8.3 预算与存储

- 累计预算上限6,000元，初始累计GPU预算180小时。当前实际累计花费、剩余金额、GPU已用小时和实时价格没有在本轮核准，均不能写为0。
- 大视频、解压、特征和模型默认留服务器；本地保留代码、回执、清单、学习材料与历史文件。本README只建立索引，不迁移或删除资产。
- 实例入口已于2026-11-23更新为 westb 48643，并用现有SSH key成功连通。`/srv/video_evidence_v1`和`/srv/video_evidence_v1_extension`均存在，两个catalog哈希与历史记录一致。当天16:27观测为NVIDIA GeForce RTX 3080 Ti 12GB，GPU空闲；数据盘100GiB剩余约20.37GiB。当前实例的账单与计费状态仍未知。
- 旧端点、空闲GPU、过往QC或窗口结束均不构成新GPU批次授权。报告未改变资源安排。

## 9. 下一步最有价值的工作

本节是建议续接顺序，不是已经发出的执行指令。

1. **固定唯一评测输入版本。** 以A10公开清单和A12/B10审查为起点，保留unknown祖先和暂缓样本；修正派发ID日期歧义，锁定manifest/代码/权重/配置/角色与指标。公开描述性评测资格与机制归因资格分开签收。
2. **修复强基线首批执行链。** C先解决D3离线模型初始化和v2局部变量错误，做固定有界输入的真实端到端输出；失败原因、实际编码调用和预测文件必须完整保存。通过首批工程门后，才按数据与资源门放行正式评测。
3. **补证优先围绕缺口。** 来源独立性、T2V/I2V生成条件、精确输入/父链和原生时间是主要缺口。补充样本应增加新的来源/生成器/传播条件证据，不能仅以文件数量增长衡量价值。
4. **在合格协议上建立强基线表。** 分生成器、来源、传播与采样条件报告AUROC/AP等预定指标，单类cell明确undefined；训练、校准、测试角色严格分离，区间按有效独立单位设计。
5. **再提出单个新机制。** 明确反事实预测、最强普通codec/content替代解释和停止条件，先通过CPU反例。仅在数据、科学与资源门同时满足后安排五seed机制pilot。
6. **由主表维护者同步状态。** 将V1新交付、旧任务冻结和真实依赖更新进主DAG；本整理窗口仅提供证据建议，不并发改表。

可优先开展不依赖新GPU的来源补证和基线软件修复。不得凭改名或调参恢复已否证42D主张，也不继续同质LIF/DINO/pair变体。

## 10. 云端实例与数据读取

### 10.1 当前实例状态

项目维护者于2026-11-23提供了更新后的 westb SSH入口，替代旧端点。使用现有SSH key完成只读核验，观测时间为**2026-11-23 16:27:00（北京时间）**。

| 项目 | 本轮实测 | 验证范围 |
|---|---|---|
| 原始数据索引 | `assets=9,236` | SQLite只读计数，SHA256与历史验收一致 |
| 扩展数据索引 | `assets=3,000` | SQLite只读计数，SHA256与历史验收一致 |
| 数据/特征入口 | 两个数据根、DINO特征目录、查询脚本存在 | 未全量重算媒体/特征哈希，未重新解码 |
| GPU | NVIDIA GeForce RTX 3080 Ti，12,288MiB总显存，已用0MiB，利用率0% | nvidia-smi即时观测；未返回GPU计算进程 |
| CPU/内存 | 本轮未返回cgroup文件；不要用宿主可见资源推断配额 | 资源口径以新实例后续核验为准 |
| 数据盘 | 总计100GiB，空闲21,867,737,088字节，约20.37GiB | 测量实际`/root/autodl-tmp`挂载，非系统盘 |
| 费用 | 未知 | 未取得实付、报价、余额或计费停止证明 |

两份catalog SHA分别为`88eb04da2deaea80a893aedf80acfa3437adbb5079ceed600e541f930deabe77`和`4c1ae61877709b09fa857f3f9c9d6a85b3e4ff5c06cfaa5c00bc0d5218b775b6`；2026-11-23在新实例上重核后未变。当前GPU为RTX 3080 Ti 12GB，显存已用0MiB、利用率0%，数据盘100GiB中剩余约20.37GiB，未见GPU计算进程。它们与10月8日回执及A输入锁相符。**索引未变不证明全部底层媒体仍逐字节完整，也不升级祖先、权利和机制验收资格。**

完整只读结果见[CLOUD_READONLY_CHECK_20261123.json](docs/project-status-20261016/CLOUD_READONLY_CHECK_20261123.json)。本次仅核验和文档同步，没有启动实验、安装依赖或移动云端媒体。裸`python3`在当前非交互PATH中不可用，使用已核验的绝对路径`/root/miniconda3/bin/python`。服务器代码仓库当前为`server-cvpr27`分支，提交`d35c63002361b3e7fccdbd797dc28e28dda8efbb`，工作树无未提交改动。

公开仓库使用连接参数占位符。实际端口、主机和登录凭据由维护者通过私密渠道提供，密码与私钥不得写入README、命令脚本、日志或Git。

```bash
# 先在本地设置维护者提供的 VIDEO_HOST / VIDEO_PORT / VIDEO_USER。
# 使用已配置的SSH key；如需密码，由SSH交互提示输入。
ssh -p "$VIDEO_PORT" "$VIDEO_USER@$VIDEO_HOST"
```

### 10.2 数据布局（历史内容核验2026-10-08；新实例入口复核2026-10-16）

| 入口 | 历史用途 |
|---|---|
| `/srv/video_evidence_v1` | 原始v1、传播派生、工具与特征索引 |
| `/srv/video_evidence_v1_extension` | Luma/Pika/Vidu/OpenVid-HD扩展包 |
| `/root/autodl-tmp/cvpr27/data/video_evidence_v1` | 原始v1实际位置 |
| `/root/autodl-tmp/cvpr27/data/video_evidence_expansion_20261008/range_subset_v1` | 扩展包实际位置 |
| `/srv/video_evidence_v1/operational_20261008/catalog.sqlite` | 原包可查询索引 |
| `/srv/video_evidence_v1_extension/operational/catalog.sqlite` | 扩展包可查询索引 |
| `/srv/video_evidence_v1/runs/dino_features` | 4,425份旧协议特征的历史缓存位置 |

原始v1历史构成：RoboVid-SM clean 4,000，AEGIS Hard Test clean 436，传播派生4,800，共9,236文件。扩展3,000条：Luma/Pika/Vidu各500，OpenVid-HD真实1,500；扩展基础QC为2,999通过、1条解码损坏。两包共12,236文件、11,836唯一SHA，后续A8/A10统计见第6节。

`operational_20261008/`的历史入口包括`catalog.jsonl`、`manifest.remote.jsonl`、`parent_links.jsonl`、`coverage.tsv`、`duplicate_audit.json`和`feature_index.jsonl`。扩展的恢复后有效记录为`manifest.recovered.jsonl`；首次失败记录保留。

以下是已有交接中的查询方式。本轮已确认所列Python、查询脚本和SQLite路径存在且两个索引哈希匹配，未重新执行模型或全量媒体检查：

```bash
/root/miniconda3/bin/python /srv/video_evidence_v1/tools_20261008/query_catalog.py \
  --catalog /srv/video_evidence_v1/operational_20261008/catalog.sqlite \
  --package AAGenvid_RoboVidSM_v02 --split train --variant clean \
  --generator OpenSora --limit 10

/root/miniconda3/bin/python /srv/video_evidence_v1/tools_20261008/query_catalog.py \
  --catalog /srv/video_evidence_v1_extension/operational/catalog.sqlite \
  --generator Luma --status qc_pass --limit 10
```

来源数据的`split=train`不能替代冻结的`selection_role`。旧4,425份DINO缓存仅在原输入、采样和特征合同兼容时复用，不能直接当作新的统一物理时间输入。新实例连接及小型索引核验已完成；实际运行前仍需锁定对应输入、版本和资源门，连接成功不放行训练。

历史公开扩展来源为[AIGVDBench作者仓库](https://github.com/LongMa-2025/AIGVDBench)及[数据仓库](https://huggingface.co/datasets/AIGVDBench/AIGVDBench)，固定revision `bf48acaa4920990af3dd2a511ea88e63354df305`。范围下载核验成员CRC/大小/SHA，未计算整个上游ZIP的LFS哈希；发布级许可证不替代样本级权利核验。

## 11. 资料地图与任务快照

### 11.1 本地工作区目录

以下为2026-10-16整理时的本地库存；包含尚未同步到GitHub的实验、学习和临时资料。文件数不代表有效实验数，逻辑大小不代表独立样本量。

| 目录 | 文件数 | 逻辑大小GiB | 用途 |
|---|---:|---:|---|
| `research-plan` | 1,311 | 0.431 | 计划、DAG与审查 |
| `research-runs` | 9,929 | 9.938 | 运行、数据与失败证据 |
| `research-runtime` | 6,183 | 1.872 | 实验实现与运行支持 |
| `research-code` | 2 | 0.000 | 独立代码 |
| `research-learning` | 50 | 0.063 | 教材与论文 |
| `experiments` | 44 | 0.000 | 早期及独立实验 |
| `baselines` | 33 | 0.000 | 基线实现 |
| `agents` | 3 | 0.000 | 角色规则 |
| `output` | 2 | 0.000 | 辅助输出 |
| `tmp` | 47 | 0.009 | 临时材料 |
| `root` | 7 | 0.069 | 入口、日志与历史稿件 |

### 11.2 怎样追溯材料

已有仓库入口：[研究计划说明](research-plan/README.md)、[任务适配器](research-plan/task-hermes/README.md)、[运行代码说明](research-runtime/README.md)、[历史DEVLOG](DEVLOG.md)。历史文档中的旧实例/旧next_action不能自动代表当前授权。

本次发布的[TASKS.csv](docs/project-status-20261016/TASKS.csv)包含每个任务的ID、阶段、标题、执行状态、gate、依赖和证据位置。它是快照，不覆盖维护者的主DAG。

完整本地资料索引为`research-runs/V1_ACCEPTANCE_20261009/monitor/PROJECT_MATERIAL_INDEX_20261016.csv`，含17,611项；完整项目总览为同目录`PROJECT_OVERVIEW_20261016.md`。本次仅发布分类统计与原始索引哈希，便于辨认资料版本，不将机器绝对路径和全部临时文件导入公共仓库。

关键证据的相对路径及SHA见[EVIDENCE_SUMMARY.json](docs/project-status-20261016/EVIDENCE_SUMMARY.json)。这些路径用于维护者在完整工作区查证，部分底层包尚未公开；因此这里的证据汇总也不代表完整复现包已发布。

| 材料组 | 原工作区入口 | 用途 |
|---|---|---|
| 主计划/任务表 | `research-plan/WORK_PLAN.md`、`research-plan/task-hermes/project.json` | 研究目标与依赖；存在版本滞后 |
| 同质性复盘 | `research-plan/reviews/AL91_AL144_HOMOGENEITY_AUDIT_20261004.md` | 解释为何冻结旧家族 |
| AL142/143 | `research-runs/AL142_ortho_velocity_lif/`、`research-plan/reviews/AL143_AL142_INDEPENDENT_REVIEW_20261004.md` | 五seed失败与独立审查 |
| 云端原始交接 | `research-runs/VIDEO_EVIDENCE_V1_CLOUD_READY_20261008/` | 历史上传、QC、索引与存储路径 |
| V1验收 | `research-runs/V1_ACCEPTANCE_20261009/data_audit/` | 来源/祖先、风险清单、公开评测资格 |
| 传播对照 | 同批次`propagation/ACTIVE_BUNDLE.json`及版本目录 | 指定冻结版本，不用旧包代替 |
| 基线状态 | 同批次`baselines/RUN_MATRIX.md`、`d3_cpu_consumption_v1/` | 方法身份、输入合同与失败回执 |
| ReStraV开发 | `baselines/restrav_inference_runner_v1/` | 有限开发交付，非完整评测成绩 |
| CPU反例 | 同批次`fingerprint_cpu/COUNTEREXAMPLES.md` | 42D机制NO-GO的依据 |
| 协调历史 | 同批次`monitor/` | 派发去重、观察时间、失败与依赖 |
| 学习材料 | `research-learning/video_forensics_foundations_20261009/` | 教材、论文卡片、术语、练习 |

外部资产包括AAGenvid视频工作区，以及ExImage-v2、GenImage、AIGCDetectBenchmark、AIGIBench、Chameleon、CASIA v1、社交媒体版本和派生扰动图片集。本轮未枚举这些外部磁盘；图像资源可辅助静态对照，不能替代视频来源、时间和祖先证据。其存在不代表已全部使用或符合当前v1协议。

## 12. 基础知识与论文学习

学习包含12模块基础教材、11篇核心论文导读、6篇扩展阅读、术语表及第一课。建议顺序：**Shortcut learning → GenVidBench → D3**，再进入ReStraV、原生尺度、压缩域和时间过度连贯。

下面沿用2026-10-09学习包中已记录的论文入口；本轮是资料整理，没有重新核验网页变更或复现作者结果。论文题目中的数据规模是其论文范围，不等于本项目已经取得相同规模数据。第三方论文PDF不在本次提交中再分发。

| 编号 | 论文 | 公开入口 |
|---|---|---|
| P01 | Denoising Diffusion Probabilistic Models | [正式落地页](https://proceedings.neurips.cc/paper_files/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html) · [开放PDF](https://arxiv.org/pdf/2006.11239v2) · [作者代码](https://github.com/hojonathanho/diffusion) |
| P02 | High-Resolution Image Synthesis with Latent Diffusion Models | [正式落地页](https://openaccess.thecvf.com/content/CVPR2022/html/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.html) · [开放PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.pdf) · [作者代码](https://github.com/CompVis/latent-diffusion) |
| P03 | Shortcut learning in deep neural networks | [期刊页面](https://www.nature.com/articles/s42256-020-00257-z) · [合法开放PDF](https://arxiv.org/pdf/2004.07780v5) · [作者toy代码](https://github.com/rgeirhos/shortcut-perspective) |
| P04 | DINOv2: Learning Robust Visual Features without Supervision | [原始记录](https://arxiv.org/abs/2304.07193) · [开放PDF](https://arxiv.org/pdf/2304.07193v2) · [作者代码](https://github.com/facebookresearch/dinov2) |
| P05 | Surrogate Gradient Learning in Spiking Neural Networks | [IEEE身份页](https://ieeexplore.ieee.org/document/8891809) · [开放PDF](https://arxiv.org/pdf/1901.09948v2) |
| P06 | GenVidBench: A 6-Million Benchmark for AI-Generated Video Detection | [AAAI正式页面](https://ojs.aaai.org/index.php/AAAI/article/view/38587) · [开放PDF](https://ojs.aaai.org/index.php/AAAI/article/download/38587/42549) · [作者项目/数据代码入口](https://genvidbench.github.io/) |
| P07 | D3: Training-Free AI-Generated Video Detection Using Second-Order Features | [原始记录](https://arxiv.org/abs/2508.00701) · [CVF开放PDF](https://www.openaccess.thecvf.com/content/ICCV2025/papers/Zheng_D3_Training-Free_AI-Generated_Video_Detection_Using_Second-Order_Features_ICCV_2025_paper.pdf) · [作者代码](https://github.com/Zig-HS/D3) |
| P08 | AI-Generated Video Detection via Perceptual Straightening | [原文记录](https://arxiv.org/abs/2507.00583) · [开放PDF v4](https://arxiv.org/pdf/2507.00583v4) · [NeurIPS正式PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/1d9a43752c2819e03967c5c1b708169c-Paper-Conference.pdf) |
| P09 | Preserving Forgery Artifacts: AI-Generated Video Detection at Native Scale | [ICLR正式页面](https://proceedings.iclr.cc/paper_files/paper/2026/hash/20e45668fefa793bd9f2edf19be12c4b-Abstract-Conference.html) · [正式开放PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/20e45668fefa793bd9f2edf19be12c4b-Paper-Conference.pdf) · [作者代码](https://github.com/mgiant/Qwen2.5ViT-AIGVDetection) |
| P10 | Beyond Pixels: Mining Compressed Domain Artifacts for Efficient AI-Generated Video Detection | [PMLR正式页面](https://proceedings.mlr.press/v306/zhu26ap.html) · [开放PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhu26ap/zhu26ap.pdf) |
| P11 | Training-free Detection of Text-to-video Generations via Over-coherence | [CVF正式页面](https://openaccess.thecvf.com/content/WACV2026/html/Brokman_Training-free_Detection_of_Text-to-video_Generations_via_Over-coherence_WACV_2026_paper.html) · [开放PDF](https://openaccess.thecvf.com/content/WACV2026/papers/Brokman_Training-free_Detection_of_Text-to-video_Generations_via_Over-coherence_WACV_2026_paper.pdf) · [作者代码](https://github.com/FujitsuResearch/training-free-detection-of-text-to-video-generations-via-over-coherence) |
| E01 | An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale | [原文](https://arxiv.org/abs/2010.11929) · [PDF](https://arxiv.org/pdf/2010.11929v2) · [作者代码](https://github.com/google-research/vision_transformer) |
| E02 | Learning Transferable Visual Models From Natural Language Supervision | [原文](https://arxiv.org/abs/2103.00020) · [PDF](https://arxiv.org/pdf/2103.00020) · [作者代码](https://github.com/openai/CLIP) |
| E03 | Scalable Diffusion Models with Transformers | [原文](https://arxiv.org/abs/2212.09748) · [PDF](https://arxiv.org/pdf/2212.09748v2) · [作者代码](https://github.com/facebookresearch/DiT) |
| E04 | Video Diffusion Models | [原文](https://arxiv.org/abs/2204.03458) · [PDF](https://arxiv.org/pdf/2204.03458v2) |
| E05 | AVFF: Audio-Visual Feature Fusion for Video Deepfake Detection | [CVF原文](https://openaccess.thecvf.com/content/CVPR2024/html/Oorloff_AVFF_Audio-Visual_Feature_Fusion_for_Video_Deepfake_Detection_CVPR_2024_paper.html) · [开放PDF](https://arxiv.org/pdf/2406.02951v1) |
| E06 | MVAD: A Benchmark Dataset for Multimodal AI-Generated Video-Audio Detection | [原文](https://arxiv.org/abs/2512.00336) · [开放PDF v4](https://arxiv.org/pdf/2512.00336v4) · [作者项目/数据仓库](https://github.com/HuMengXue0104/MVAD) |

对应学习主线：向量/概率/损失与指标 → 扩散和视频生成 → ViT/CLIP/DINO表征 → 时间采样和编码 → 来源/祖先留出与统计 → 机制反例与独立复现。SNN的替代梯度仅作为可选方法基础。AVFF/MVAD属于独立音视频支路。

## 13. 复现与更新约定

1. 每个实际实验锁定数据manifest、输入/代码/配置/权重哈希、角色划分、随机种子、软件环境及采样时间来源。
2. 保留逐样本预测、原始指标、失败、排除原因和资源消耗；不以最终测试集选阈值、调参或挑方法。
3. 区分软件通过、数据协议通过、机制通过和正式确认。独立科学复核必须由不同于主实现者的人或执行者承担。
4. 父任务完成且相应科学gate通过才释放成功支路；失败任务可以结项但不释放成功依赖。
5. 本次README更新没有启动模型、下载媒体、改变预算或改写主DAG。历史数字是报告记录，非本轮实验重算。
6. 云端新入口已完成限定范围只读核验，实际费用和剩余预算未知。仅仅文件存在、GPU空闲、窗口结束或QC通过都不足以放行新的科学结论。

本仓库当前提供研究记录与开发资产；完整方法、统一强基线成绩和独立最终确认结果仍待建立。
