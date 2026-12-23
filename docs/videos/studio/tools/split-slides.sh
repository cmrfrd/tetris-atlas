#!/bin/sh
# Cut a rendered project into one clip per slide, with its last frame as a
# still. Usage: tools/split-slides.sh name:first:last ...   (frames at 60 fps,
# as the editor reports them for each scene).
#
# The source is output/deck.mp4; set SOURCE to cut another render, such as
# SOURCE=output/work.mp4 for slides still in the work project. The clips are
# generated media, so they go to artifacts/, outside the source tree.
set -e
cd "$(dirname "$0")/.."
source=${SOURCE:-output/deck.mp4}
clips=${CLIPS:-../../../artifacts/output/videos/studio/slides}
mkdir -p "$clips"
for scene in "$@"; do
  name=${scene%%:*}; rest=${scene#*:}; first=${rest%%:*}; last=${rest##*:}
  start=$(echo "scale=5; $first / 60" | bc)
  length=$(echo "scale=5; ($last - $first) / 60" | bc)
  ffmpeg -v error -y -ss "$start" -t "$length" -i "$source" \
    -c:v libx264 -crf 15 -preset slow -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart "$clips/$name.mp4"
  ffmpeg -v error -y -sseof -0.1 -i "$clips/$name.mp4" -frames:v 1 -update 1 "$clips/$name.png"
done
