#!/bin/sh
# 机制核对：H.264/H.265 默认设置是否让解码后的逐帧统计量按固定帧周期起伏。
# 两个片源都是合成的（测试图加时间噪声；真实缩略图做平移缩放加时间噪声），不是自然视频。
# 结论只限编码器机制，不说明任何检测器是否受影响。
# 用法：sh codec_pulse_check.sh <输出目录> <一张真实帧的 jpg>
set -eu
OUT="$1"; IMG="$2"
mkdir -p "$OUT"
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
R="$OUT/result.txt"
ffmpeg -version | head -1 > "$R"

# 无损母版用 nut 容器：mkv 的毫秒时间基会把 1/16 s 取整，导致逐帧比较错位。
ffmpeg -nostdin -v error -f lavfi -i "testsrc2=size=832x480:rate=16:duration=8,noise=alls=8:allf=t" \
  -frames:v 128 -vsync passthrough -pix_fmt yuv420p -c:v ffv1 "$W/synth.nut"
ffmpeg -nostdin -v error -loop 1 -framerate 16 -i "$IMG" \
  -vf "scale=1920:1080:flags=lanczos,zoompan=z='1+0.002*on':x='(iw-iw/zoom)*on/160':y='(ih-ih/zoom)/2':d=1:s=480x270:fps=16,noise=alls=4:allf=t" \
  -frames:v 128 -vsync passthrough -pix_fmt yuv420p -c:v ffv1 "$W/pan.nut"

# 一列数的周期图：各周期占方差的份额
pgram() {
  awk '{ x[NR]=$1+0; N=NR; tot+=$1 }
    END { m=tot/N; pi=3.141592653589793;
      for (i=1;i<=N;i++) var+=(x[i]-m)^2;
      for (p=2;p<=10;p++) { c=0; q=0;
        for (i=1;i<=N;i++) { c+=(x[i]-m)*cos(2*pi*i/p); q+=(x[i]-m)*sin(2*pi*i/p) }
        k=(p==2)?1:2; printf " %d:%.2f", p, (var>0)? k*(c*c+q*q)/(N*var) : 0 }
      printf "\n" }' "$1"
}
# 逐帧无参考统计量：Sobel 梯度均值（锐度）与相邻帧绝对差均值
series() { # 输入视频 输出前缀
  ffmpeg -nostdin -v error -i "$1" -vf "setpts=N,sobel,signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=$2.sobel.raw" -f null -
  ffmpeg -nostdin -v error -i "$1" -vf "setpts=N,tblend=all_mode=difference,signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=$2.diff.raw" -f null -
  for k in sobel diff; do grep YAVG "$2.$k.raw" | cut -d= -f2 > "$2.$k"; done
}
report() { # 标签 前缀
  printf '%s  sharpness periods:' "$1"; pgram "$2.sobel"
  printf '%s  framediff periods:' "$1"; pgram "$2.diff"
}

for src in synth pan; do
  {
    echo
    echo "######## source=$src"
    series "$W/$src.nut" "$W/$src.src"
    report "lossless" "$W/$src.src"
  } >> "$R"
  for cfg in "x264_crf18 libx264 18" "x264_crf28 libx264 28" "x264_crf35 libx264 35" "x264_crf35_bf0 libx264 35 -bf 0" "x265_crf35 libx265 35"; do
    set -- $cfg; name="$1"; enc="$2"; crf="$3"; shift 3
    f="$W/$src.$name"
    ffmpeg -nostdin -v error -y -i "$W/$src.nut" -an -c:v "$enc" -preset medium -crf "$crf" -pix_fmt yuv420p -vsync passthrough "$@" "$f.mp4" 2>/dev/null
    ffprobe -v error -select_streams v:0 -show_entries frame=pict_type -of csv=p=0 "$f.mp4" | tr -d ',' > "$f.types"
    ffmpeg -nostdin -v error -i "$f.mp4" -i "$W/$src.nut" \
      -lavfi "[0:v]setpts=N/(16*TB)[a];[1:v]setpts=N/(16*TB)[b];[a][b]psnr=stats_file=$f.psnr" -f null - 2>/dev/null
    sed -E 's/.*psnr_y:([0-9.inf]+).*/\1/' "$f.psnr" | head -128 > "$f.y"
    series "$f.mp4" "$f"
    {
      echo "== $name ($enc crf=$crf $*)  frames=$(wc -l < "$f.types" | tr -d ' ')"
      printf 'types: %s\n' "$(head -22 "$f.types" | tr -d '\n')"
      paste "$f.types" "$f.y" | awk 'NF==2 { n[$1]++; s[$1]+=$2 } END { printf "mean PSNR_Y:"; for (t in n) printf " %s=%.2f(n=%d)", t, s[t]/n[t], n[t]; printf "\n" }'
      printf 'PSNR_Y periods:'; pgram "$f.y"
      report "decoded " "$f"
    } >> "$R"
  done
done
cat "$R"
