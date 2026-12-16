set -eu
source ../O2_ThreeViews_20261215/env.sh
sha256sum six.*py six.sh ../O2_KDHigh_20261213/{iemocap,meld}/kd.py >hashes_six
for ds in iemocap meld; do
  while true; do
    read -r idx gpu free < <(nvidia-smi -i 5 --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits |tr -d ,)
    [ "$idx" = 5 ] && [ "$free" -gt 6000 ] && break
    sleep 15
  done
  echo "$(date) $ds $idx $gpu $$"
  CUDA_VISIBLE_DEVICES="$gpu" "$py" six.py "$ds" >"$ds.extra.log" 2>&1
done
sed -e "s/('iemocap','f4','meldB')/('iemocap','meldB')/" -e "s/('teacher','view')/('six',)/" -e "s/phase+'_complete'/phase+'_six_complete'/" lanes.py >six_lanes.py
"$py" six_lanes.py student
