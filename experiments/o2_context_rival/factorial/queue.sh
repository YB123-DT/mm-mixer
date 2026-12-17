set -eu
source ../O2_ContextRival_1217/env.sh
"$py" -u prepare.py
for mode in order shape shuffle;do
  (cd ../O2_HistFact_1217_"$mode"; bash train.sh >queue 2>&1) &
  echo "$mode $!"
  if [ "$mode" = shape ];then wait;fi
done
wait
