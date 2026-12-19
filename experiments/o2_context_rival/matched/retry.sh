set -eu
for mode in random single; do
 (cd ../O2_Match1219_$mode
  mkdir failed6
  mv 0 1 42 {0,1,42}.log queue env.sh train.sh hashes environment.txt failed6/
  cp ../O2_Match1219_cross/{env.sh,train.sh} .
 )
done
until test -f ../O2_Match1219_shuffle/complete && test -f ../O2_Match1219_cross/complete; do sleep 5; done
for mode in random single;do
 test "$(nvidia-smi -i 3 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 12000
 (cd ../O2_Match1219_$mode; bash train.sh >queue 2>&1 && touch complete) &
 echo "$mode 3 $!"
done
wait
python3 report.py >scores.csv
