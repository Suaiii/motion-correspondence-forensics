# P4/P6 执行证据（2026-11-25，首批完成）

最新完成态：24来源、432视频×3seed共1296条finite预测已齐；全部额外96条长度/fps/PSNR验收完成。纯PTS变速评分精确不变，SR相对原片向高分漂移；不报告FPR或神经机制因果。LPIPS与学习codec仍属依赖缺口。下文按证据形成顺序保留历史进度，早期“待完成”已由后续完成回执替代。

## 历史执行与最终更新

24个G1 eligible真实来源的神经SR全部实际成功，非传统工具代替。官方Real-ESRGAN commit a4abfb2979a7bbff3f69f58f58ae324608821e27，BSD3，general-x4v3官方release权重SHA256 8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292，strict-load全键匹配。仅移除BasicSR registry装饰器，架构/参数不改；RGB逐帧fp32无时序上下文。area半尺寸→神经4x→area原尺寸，bicubic匹配相同半尺寸起点；最终FFV1。神经SR PSNR范围21.63–38.03、中位31.25dB；bicubic中位37.81。尚未按PSNR匹配，所以score drift不能单独归因神经属性。

P6核心312条全部完成，24来源O/V双侧：alpha0/.05/.1/.2、纯PTS1.25变速、最近邻真实重采样，另24 bicubic。alpha0及纯PTS输出与母版逐像素一致；纯PTS保留49帧，实际重采样39帧并保存原帧索引映射。映射PSNR=inf只说明保留像素未变，不代表运动/时间失真为零。alpha .05/.1/.2双侧PSNR中位55.81/49.84/43.84dB，范围见远端CPU_SUMMARY.json。

LPIPS0.1.4校准Alex权重SHA df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0；所需torchvision AlexNet官方权重两次有界取回未完成，记录LPIPS_RECEIPT阻塞，不用随机网络，不称完整LPIPS/PSNR Pareto。当前失真仅PSNR。传统x264 CRF23与ffmpeg minterpolate2x抽回的额外96条正在CPU执行，保留实际返回码；minterpolate不是神经模型。学习codec仅查得官方CompressAI SSF2020公开权重与熵编解码依赖，未部署/未做bitstream回环，不报完成。

远端 `/root/autodl-tmp/cvpr27/runs/prelim_p4_p6_20261125/`：PROTOCOL.md运行前冻结；TOOL_RECEIPT/WEIGHT_RETRY/TOOL_INVENTORY；cpu_manifest24.jsonl 312条；neural_manifest24.jsonl 24条；每条件源组、输入/输出SHA、命令、映射及PSNR。神经及CPU清单已交B共享官方CaDet三seed评分，待其GPU slot，无重复部署。当前不能报FPR或检测性能变化；24来源也不精确标定1%FPR。全部为开发数据，不访问最终封存文件，不改STATE。

附独立审查：B_BASELINE_REVIEW.md与P5_STATIC_REVIEW.md记录配对bootstrap、P5公式/恢复修复及实际特征/loss核验。

后续合同核验发现传统插帧抽回失败：select保留2倍名义fps且minterpolate尾端输出47/48帧而非49，INTERPOLATION_LENGTH_CHECK/FAILURE已保存，停止该额外批并通知B不要评分。已有312核心+24神经不受影响。修复单源明确尾端复制2帧时长、显式原fps和49帧截断，待逐PTS/像素核验，不把修复代码当成功结果。

首seed实际评分336/336完成：纯PTS1.25两臂24来源在full/artifact/semantic三分数变化全精确0，输入与采样sanity通过。真实neural SR full均值漂移+1.908（来源配对bootstrap95% [1.190,2.607]），bicubic+.768 ([.412,1.284])；同源SR−bicubic差+1.140 ([.075,2.018])。该差仍混杂画质/重建内容，不是神经属性的机制归因，更不是FPR。alpha混合各档mean漂移区间均跨0，没有单调消除证据；真实重采样+.485区间[-.108,1.414]。seed1/2待GPU预约，不将单seed写三seed。全分支与条件见远端SCORE_DRIFT_SUMMARY.json。

更新：核心三seed现1008/1008全部实际评分且finite。SR真实full漂移三seed为+1.908/+1.890/+2.112，来源95%CI分别[1.190,2.607]/[1.107,2.736]/[1.478,2.782]；bicubic+.768/+.765/+.461，各CI不跨0。纯PTS两臂每seed三分支全精确0。该结果支持固定SR条件下分数向生成侧漂移，不支持已测FPR或神经特异机制。修复后的额外96（x264/传统插帧）全部49帧与原fps有理数等值，通过逐帧ffprobe验收，额外评分仍待预约；旧失败产物不准入。

完整同源SR−bicubic差：三seed均值+1.140/+1.125/+1.651，95%CI [.075,2.018]/[-.020,2.091]/[.914,2.385]，seed1区间跨0。因此不能说三seed均确认超过传统对照，且画质混杂仍未解除。

额外96×3评分亦完成，总1296=432视频×3seed，全部finite。修复传统插帧even抽回full漂移O约−.055/−.038/−.133，V约−.102/−.098/−.102，所有来源95%CI跨0；该对照保留原采样时刻，不能当强时间痕迹消除。x264 CRF23双侧全seed向高分漂移（O+.64–.74，V+.58–.75，各CI不跨0），双侧同向漂移本身不证明AUROC下降。完整每分支区间保存在SCORE_DRIFT_SUMMARY.json。旧失败插帧未混入任何评分。

质量核验最终齐96/96：传统插帧恢复原时刻PSNR中位52.71dB（51.95–56.28），x264中位40.05dB（32.18–46.63）；逐index比较已建立同49帧/native fps，详extra_quality24.jsonl。首批P4/P6可执行交付完成；LPIPS与学习视频codec仍明确依赖缺口，未把它们记negative。
