# H3 首秒再压缩探针：开发测量

1800/1800完成，0失败；240个四档CRF组无响应ties。实际源码probe.py、analyze.py、paired.py及最终summary.json、paired_and_loss.json、analysis_final.log均已回传；summarize.py未执行（依赖scipy），不可当实际运行脚本。

协议在冒烟前写入PROTOCOL.json：每视频首1秒、原生尺寸/帧率libx264 medium yuv420p，CRF18/28/38，2线程；响应为共同8fps/224×224灰度解码MSE的log1p均值。没有采用JPEG帧缓存。单临时视频自动清理，不外推完整片段。首个real原片/探针30帧PTS从0到.966667逐项相同；其余输入未逐项检查时间戳，实际解码样本数保存在responses.jsonl。

同源CRF23/28/33/38秩相关使用负响应：各臂24来源×2 GOP，均值real .97083、Hunyuan .99583、Wan1.000、paired_O .98750、paired_V .99583，中位均1。支持首秒响应恢复同编码链CRF档位。

但同CRF下配对V−O响应有系统偏移：original .11642，来源bootstrap95%区间[.09915,.13333]；CRF28 default .03783[.02703,.04876]；CRF38 default .03602[.02086,.05199]。这反对类无关/与取证线索解耦的强解释。没有事前等效界值，不能用不显著宣称相近。

缩放条件仅为原始片直接缩放/编码，没有缩放×CRF档位的交叉网格，故不能计算“缩放后CRF恢复rho”，该事前预测在现有1800设计中不可判定；不可把跨原始分辨率差异称缩放失效。

重要解释更正：analyze.py及paired.py中的delta_loss是softplus作用于scores.score。经代码核查，score=z_sem+z_art，是标准化融合分数，不是校准logit。因此文件名loss_association仅为历史实现标签，数值应称分数surrogate，不能称实际检测损失。其来源bootstrap关联多数跨0；paired_V约−.292[−.532,−.0016]，亦非预期一致正关系，且混合条件可共同驱动。已有CaDet缓存预测与新首秒探针输入协议不同，无受控重放；不能支持性能损失预测或有效门控。H3整体不通过“解耦退化估计”门槛，恢复档位只部分成功。

H2协助测试：最初impulse_memory_True失败日志与修正正对照幅度后的19/19通过日志保存本地runs/snn_h2_20261128；四臂各1201参数，仅软件检查通过。
