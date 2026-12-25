# B｜手工 Goal Prompt：只验一条原生材料链

**未发起。** 供用户另行决定是否手动派发。当前独立来源准入 0。只有总控已独立签收并指定**唯一**一份去标识化元数据回执，且另行交付其可信摘要时，才值得派发。没有回执不要用合成样例顶替。

```text
/goal
负责 OPTIMIZATION / B。只做一次原生材料链的元数据前置检查，不做实验。

从本地 ~/Research/worktrees/snn-optimization-b 的 snn/retention-b 接手，记录实际 HEAD。
须包含正式交接 8f382bd9ac67c917213ee2b71dc6c4661af1bad6；工作树不干净、版本不符即停。
读 research/records/2026-12-24-snn-retention/b/ 的 RESULTS.md、MATERIALS.md
和 REPLICATION_CONTRACT.md。核对 research-code/snn_mast_baseline/retention_b/replication_contract.py
的 SHA-256 为 a253751d59ef560329de959de5f268e61d218cc3d9c5754bf3e06d0ebf4d2678。不得改脚本或判据。

只接受总控事先盲选并锁定的同库一个未分配来源簇、一个成员、一个角色。
只用获准的单份既有 JSON 元数据和独立渠道给出的原始字节 SHA-256。
缺授权、指定对象不唯一、无人独立核签、缺回执或可信摘要，立即报告 STOP 和首项缺件，
不读输入、不自行挑选、不生成授权摘要、不找替补。

确认 CHAIN_RECEIPT_JSON 仅指向上述授权元数据、CONTROLLER_SHA256 为总控交付值后，
从仓库根只运行一次：
python3 -B research-code/snn_mast_baseline/retention_b/replication_contract.py --controller-sha256 "$CONTROLLER_SHA256" < "$CHAIN_RECEIPT_JSON"

核对来源簇和盲查、权限、划分、实拍母片或 T2V 提交/版本/任务、首出字节与探针绑定，
原生尺寸、帧率、全帧 PTS、time_base、编码历史和首窗。只认原件实测和已签收的证据。
失败、证据矛盾或未知即停；成功也只报 METADATA_OK_STOP，不重试、不换片。
只回传分支、HEAD、脚本摘要、执行与否、退出码、结论和首项缺件。
不披露身份、凭据、路径、提示词或逐帧记录。独立准入仍为 0。

不得下载、开媒体、查封存、重用 989/993 或旧校准、扫库、分配来源、定阈、评分、
开复验、调 hard/G、训练、占 GPU、启动队列、上传平台或发起后续 Goal。需扩容立即停报。
```
