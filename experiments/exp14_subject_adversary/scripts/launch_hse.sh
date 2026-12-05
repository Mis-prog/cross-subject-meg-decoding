#!/bin/bash
# Запуск серии v2 exp14 на кластере ВШЭ с логин-узла.
#
#   bash experiments/exp14_subject_adversary/scripts/launch_hse.sh pilot   # проверки + 4 условия фолда 0
#   bash experiments/exp14_subject_adversary/scripts/launch_hse.sh rest     # фолды 1-5 (после пилота)
#   bash experiments/exp14_subject_adversary/scripts/launch_hse.sh full     # проверки + вся серия, 24 задачи
#   bash experiments/exp14_subject_adversary/scripts/launch_hse.sh status   # очередь и диагностика по задачам
#
# Аргументы: [pilot|rest|full|status] [canon] [out]
# Нельзя запускать, пока идут задачи серии v1 в том же checkout: шаг eval хеширует код.
# После серии: забрать $out/eval и $out/runs/*/metrics.csv в
# experiments/exp14_subject_adversary/exp14_subject_adversary_v2/ и локально запустить paired_comparison.py.

set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

mode=${1:-pilot}
canon=${2:-/home/isemenkov/shared-datasets/LISA/preprocessed}
out=${3:-outputs/exp14_subject_adversary_v2}
protocol=experiments/exp14_subject_adversary/protocol_v2.json
runner=code/scripts/exp10_shared_matrix/run_experiment.py
sbatch_script=experiments/exp14_subject_adversary/scripts/run_hse_v2.sbatch
lisa_pin=ff9412e193a3877d07a27b644eb8a2575d357a32

preflight() {
    local fail=0
    local pin
    pin=$(git -C code/LISA rev-parse HEAD)
    [ "$pin" = "$lisa_pin" ] || { echo "LISA на $pin, ожидается $lisa_pin"; fail=1; }
    [ -z "$(git -C code/LISA status --porcelain)" ] || { echo "code/LISA изменён: манифест серии его хеширует"; fail=1; }
    grep -q "def adversarial_step" "$runner" || { echo "run_experiment.py серии v1: обновите код"; fail=1; }
    grep -q "def features" code/scripts/exp10_shared_matrix/model.py \
        || { echo "model.py серии v1: обновите код"; fail=1; }
    if squeue -h -u "$USER" -n exp14 2>/dev/null | grep -q .; then
        echo "Идут задачи серии v1 (exp14): дождитесь их завершения или отмените (scancel --name=exp14)."
        fail=1
    fi
    local count
    count=$(.venv/bin/python "$runner" tasks --protocol "$protocol" | wc -l | tr -d ' ')
    [ "$count" = 36 ] || { echo "tasks вернул $count задач, ожидается 36"; fail=1; }
    .venv/bin/python experiments/exp12_paired_shared_matrix/scripts/check_data.py --canon "$canon" || fail=1
    if [ -d "$out/eval" ] && [ -n "$(ls -A "$out/eval")" ]; then
        echo "В $out/eval уже есть результаты ($(ls "$out/eval" | wc -l | tr -d ' ') задач); готовые задачи будут пропущены."
    fi
    return "$fail"
}

submit() {
    mkdir -p "$out/logs"
    sbatch --array="$1%4" --output="$out/logs/%A_%a.log" "$sbatch_script" "$canon" "$out"
}

status() {
    squeue -u "$USER" --name=exp14v2 -o "%.10i %.12j %.8T %.10M %.12N" 2>/dev/null || true
    echo "--- последние эпохи каждой задачи ---"
    for csv in "$out"/runs/*/metrics.csv; do
        [ -f "$csv" ] || continue
        printf '%s: ' "$(basename "$(dirname "$csv")")"
        .venv/bin/python - "$csv" <<'EOF'
import sys
import pandas as pd
m = pd.read_csv(sys.argv[1]).tail(3)
print('  '.join(f"ep{int(r.epoch)} val10={r.val_top10:.3f} adv_acc={r.adv_acc:.3f} "
                f"adv/clip={r.adv_grad_capped:.2f} |A|={r.subject_matrix_norm:.2f}" for r in m.itertuples()))
EOF
    done
    echo "--- оценённые задачи ---"
    ls "$out/eval" 2>/dev/null || echo "(пока нет)"
}

case "$mode" in
    pilot) preflight && submit 0-3 ;;
    rest) preflight && submit 4-23 ;;
    full) preflight && submit 0-23 ;;
    status) status ;;
    *) printf 'Неизвестный режим: %s\n' "$mode" >&2; exit 2 ;;
esac
