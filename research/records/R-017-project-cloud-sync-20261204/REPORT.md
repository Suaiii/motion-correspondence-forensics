# 项目、云服务器与 GitHub 同步核验

核验日期：2026-12-04（Asia/Shanghai）。用户授权重新访问项目与云服务器并同步 GitHub。本次不启动新训练、不改变已采用研究方向。

## 当前结论

当前主线以 BRIEF/WORK_PLAN 的最新用户决定为准：SNN 与传播鲁棒性，聚焦可观测压缩历史；V/P 是辅助实验。12/02 的 M1–M5 仍为建议，未因本次同步自动采用。

云端可连接，RTX 3080 Ti 空闲、显存占用0、未见项目Python实验进程；250GiB数据盘约余18GiB。当前云端Git HEAD为d35c630，已跟踪文件无修改；实验、模型及数据主要为未跟踪产物。此为瞬时资源观测，不代表连续监控或计费状态。

P2实际已有72份生成结果及GENERATION_AUDIT、P2_READOUT_SUMMARY，先前“仍在生成”已过时。P3/P7及其他先导完成状态沿用已验收报告。N3实际25份训练回执均为10epochs/3060updates；重新获取5份seed指标并聚合，五臂宏AUROC为.8092/.8102/.8123/.8177/.8120，与12/02记录一致。这里是回执和摘要对账，不是独立重训或逐样本科学复验。

## 代码与证据

[CLOUD_AUDIT.json](CLOUD_AUDIT.json)记录云端文件SHA、资源和P2验收；[VERIFICATION.json](VERIFICATION.json)记录41份下载文件SHA核验及N3重聚合。下载共44份小文件，保存在cloud_snapshot/；训练数据、权重、特征和大规模预测留服务器。

[CODE_COMPARISON.json](CODE_COMPARISON.json)比较28份云端Python/脚本文件。本地17份同路径同SHA；4份snn_mast_baseline文件不同，另7份无相同本地路径（含独立3fps执行版本）。差异版本保存在cloud_snapshot/research-code/，没有覆盖本地较新版本。重放训练须结合inputs.sha256和launch脚本确认实际版本，不把本地目录与云端旧baseline目录强行视为相同。93份本地/快照Python源码通过语法解析；本次未重跑训练测试套件。

## GitHub 同步边界

GitHub origin/master此前比本地基线多66ac48e文档提交。保留其状态资料与原首页历史快照，首页更新为当前入口。纳入本地已积累的研究方向修订、源码、协议、紧凑结果和本次核验；大体积逐样本预测、第三方论文HTML、视频抽帧、压缩包、模型及凭据不纳入提交。

现存本地改动不被重置；云端实验目录不执行git pull或清理。本次GitHub发布不意味着云端旧checkout已部署为新版本。
