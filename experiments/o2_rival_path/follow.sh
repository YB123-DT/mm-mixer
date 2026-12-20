set -eu
ds=$2
while [ ! -e "$ds.done" ];do
  tmux has-session -t "Pers_$ds" 2>/dev/null || test -e "$ds.done" || exit 1
  sleep 10
done
test "$(find . -path "./${ds}_P*/verified.json" |wc -l)" -eq 12
if test "$ds" = f4; then bash launch.sh "$1" "$2" A0 A2 A3;else bash launch.sh "$1" "$2" A2 A3;fi
touch "$ds.extra"
