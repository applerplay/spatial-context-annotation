#!/usr/bin/env bash
# 下载两个全盲队列 (约 1.5 GB, 不含组织图像原片), 只列文件名与标签计数, 不做任何分析:  bash run_18b_download.sh
set -u; HERE="$(cd "$(dirname "$0")" && pwd)"; D=${SD_DIR:-/mnt/e/spatial_diff/dataset}; O=$HERE/../../results/precheck_blind; mkdir -p "$O"
(cd "$HERE/../../docs" && sha256sum -c 16_冻结记录.sha256) || { echo "冻结文件被改动, 停止"; exit 1; }
# 1) HER2+ 乳腺癌 (Andersson 2021): 作者的 GitHub 仓库, 固定 commit, 只取计数矩阵 / 病理标签 / 组织内点
if [ ! -d "$D/her2st/.git" ]; then git clone --filter=blob:none --no-checkout https://github.com/almaan/her2st.git "$D/her2st" || exit 1; fi
cd "$D/her2st" && git sparse-checkout set data/ST-cnts data/ST-pat/lbl data/ST-spotfiles && git checkout -q 85df7411b987a7dec3feff9718b869a7a82091ec || exit 1
# 2) 结直肠癌 (Valdeolivas 2024): Zenodo 7760264, CC BY 4.0, 逐个核对 md5; 中断后重跑即可续传
mkdir -p "$D/crc_valdeolivas/zip" && cd "$D/crc_valdeolivas" || exit 1; bad=0
while read -r m f; do
  echo "$m  zip/$f" | md5sum -c --status 2>/dev/null || wget -c -nv --tries=5 -O "zip/$f" "https://zenodo.org/records/7760264/files/$f?download=1"
  if echo "$m  zip/$f" | md5sum -c -; then [ -d "${f%.zip}" ] || python -m zipfile -e "zip/$f" "${f%.zip}"; else bad=1; fi
done <<'L'
92882eb0db7c2cacc5077cb5fc9578fd Pathology_SpotAnnotations.zip
608a39f21da059024121407967a76b8a SN048_A121573_Rep1.zip
a9f516ca415ad68be283ef0b431c35ce SN048_A121573_Rep2.zip
8aec27998074f672fcdaba6faa609da0 SN048_A416371_Rep1.zip
9a49067a4a6d89521601b562011dc02e SN048_A416371_Rep2.zip
b26940f8bf3b3e9855b0a116825e638c SN123_A551763_Rep1.zip
b5aa2ee18977b0be67a72ff2b966ab26 SN123_A595688_Rep1.zip
0e589a2c96546fff5ca21cb18d597791 SN123_A798015_Rep1.zip
08e3c7fe308db62b658cacc6b4be4e1c SN123_A938797_Rep1_X.zip
adf0ea575a09f473fa4ceb465a6ec66e SN124_A551763_Rep2.zip
808ed49a24eea7d41c575d8c238caa76 SN124_A595688_Rep2.zip
db421ccd3e1be463573be562c3266aef SN124_A798015_Rep2.zip
ee145e0f97146586baa8ef95edae05b0 SN124_A938797_Rep2.zip
4a185c5e1bf88995ee0c03dbb4e8b63c SN84_A120838_Rep1.zip
d59ffee02162ba7b900199786e536a30 SN84_A120838_Rep2.zip
L
{ date; echo "== her2st"; git -C "$D/her2st" rev-parse HEAD; find "$D/her2st/data" -type f | sort; echo "== crc"; find "$D/crc_valdeolivas" -type f -not -name '*.png' -not -name '*.jpg' | sort; } > "$O/download_inventory.txt"
[ $bad = 0 ] && echo "下载完成, 校验全部通过" || echo "有文件校验失败, 请重跑本脚本"
