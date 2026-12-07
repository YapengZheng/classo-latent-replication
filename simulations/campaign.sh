#!/bin/bash
# One-submission simulation campaigns.
#
#   ./campaign.sh submit <spec.yaml> [--dry-run]   submit the whole campaign (3 jobs)
#   ./campaign.sh status <spec.yaml | root>        progress per design, queue state
#   ./campaign.sh cancel <spec.yaml | root>        cancel the campaign's jobs
#
# "submit" sends exactly three SLURM jobs, chained by dependencies:
#   cmp_<name>_prep  1 task       expands the spec into the unit list (manifest)
#   cmp_<name>_work  ONE array of <workers> tasks: each worker pulls units
#                    (runner, config, seed) from the manifest until none is left
#   cmp_<name>_fin   1 task       checks all outputs, writes STATUS.txt and runs
#                    finalize_cmd (e.g. the table script) if everything is done
# Rerunning "submit" on the same spec runs only the units still missing.
# Spec format and examples: campaigns/README.md. Worker logic: revision/campaign.py.
# Only bash and SLURM commands run on the login node; all Python runs in jobs.

set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

die() { echo "ERROR: $*" >&2; exit 1; }

# Top-level scalar "key: value" from a flat YAML (quotes and trailing comments stripped).
get() {
    local v
    v=$(sed -n "s/^$1:[[:space:]]*//p" "$2" | head -1 | sed -e 's/[[:space:]]\{1,\}#.*$//' -e 's/[[:space:]]*$//')
    v="${v#\"}"; v="${v%\"}"; v="${v#\'}"; v="${v%\'}"
    printf '%s' "$v"
}

# D-HH:MM:SS | HH:MM:SS | MM:SS | MM  ->  seconds
to_seconds() {
    local t="$1" d=0 h=0 m=0 s=0
    if [[ "$t" == *-* ]]; then d="${t%%-*}"; t="${t#*-}"; fi
    IFS=: read -r -a p <<< "$t"
    case ${#p[@]} in
        3) h=${p[0]}; m=${p[1]}; s=${p[2]} ;;
        2) m=${p[0]}; s=${p[1]}; [[ "$1" == *-* ]] && { h=${p[0]}; m=${p[1]}; s=0; } ;;
        1) m=${p[0]} ;;
        *) die "cannot parse time '$1'" ;;
    esac
    echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s ))
}

resolve_root() {  # arg: spec file or campaign root
    if [[ -d "$1" ]]; then (cd "$1" && pwd); return; fi
    [[ -f "$1" ]] || die "no such spec or directory: $1"
    local r; r=$(get root "$1"); r="${r/#\~/$HOME}"
    [[ -n "$r" ]] || die "$1: no 'root:'"
    echo "$r"
}

cmd="${1:-}"; shift || true
case "$cmd" in
submit)
    SPEC="${1:-}"; [[ -f "$SPEC" ]] || die "usage: ./campaign.sh submit <spec.yaml> [--dry-run]"
    DRY=0; [[ "${2:-}" == "--dry-run" ]] && DRY=1
    SPEC="$(cd "$(dirname "$SPEC")" && pwd)/$(basename "$SPEC")"

    NAME=$(get name "$SPEC");          [[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || die "spec: bad or missing name"
    ROOT=$(resolve_root "$SPEC")
    PY=$(get python "$SPEC");          PY=${PY:-python3}
    WORKERS=$(get workers "$SPEC");    WORKERS=${WORKERS:-128}
    MEM=$(get mem "$SPEC");            MEM=${MEM:-4G}
    TIME=$(get time "$SPEC");          TIME=${TIME:-1-00:00:00}
    RESERVE=$(get reserve_minutes "$SPEC"); RESERVE=${RESERVE:-30}
    PART=$(get partition "$SPEC");     QOS=$(get qos "$SPEC");  EXCL=$(get exclude "$SPEC")
    FMEM=$(get finalize_mem "$SPEC");  FMEM=${FMEM:-8G}
    FTIME=$(get finalize_time "$SPEC"); FTIME=${FTIME:-01:00:00}
    BIGW=$(get big_workers "$SPEC");   BIGW=${BIGW:-0}
    BIGMEM=$(get big_mem "$SPEC");     BIGMEM=${BIGMEM:-8G}
    [[ "$WORKERS" =~ ^[1-9][0-9]*$ && "$WORKERS" -le 1000 ]] || die "workers must be 1..1000"
    [[ "$BIGW" =~ ^[0-9]+$ && "$BIGW" -le 1000 ]] || die "big_workers must be 0..1000"
    if [[ "$BIGW" -eq 0 ]] && grep -qE '^big:' "$SPEC"; then
        die "spec has big-memory units ('big:') but big_workers is 0: no worker could run them"
    fi
    SECS=$(to_seconds "$TIME")

    # Never run two submissions of one campaign at once (claims would clash).
    QUEUED=$(squeue -h -u "$USER" -o "%j") || die "squeue failed"
    if grep -qE "^cmp_${NAME}_(prep|work|big|fin)$" <<< "$QUEUED"; then
        die "jobs of campaign '$NAME' are still queued or running (./campaign.sh status $ROOT)"
    fi

    # --open-mode=append: a worker requeued after a node failure appends to its
    # log instead of truncating it (2026-11-07: NODE_FAIL lost 56 workers' logs)
    COMMON=(--parsable --kill-on-invalid-dep=yes --open-mode=append)
    [[ -n "$PART" ]] && COMMON+=(--partition="$PART")
    [[ -n "$QOS" ]]  && COMMON+=(--qos="$QOS")
    [[ -n "$EXCL" ]] && COMMON+=(--exclude="$EXCL")
    THREADS="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"

    PREP_WRAP="cd $BASE_DIR && $THREADS && $PY revision/campaign.py prepare --spec $ROOT/campaign.yaml"
    WORK_WRAP="cd $BASE_DIR && $THREADS && $PY revision/campaign.py worker --root $ROOT --python $PY --time-limit $SECS --reserve $RESERVE --classes normal"
    BIG_WRAP="cd $BASE_DIR && $THREADS && $PY revision/campaign.py worker --root $ROOT --python $PY --time-limit $SECS --reserve $RESERVE --classes big,normal --rescue-killed"
    FIN_WRAP="cd $BASE_DIR && $THREADS && $PY revision/campaign.py finalize --root $ROOT"

    echo "campaign  $NAME"
    echo "  spec    $SPEC"
    echo "  root    $ROOT"
    echo "  code    $(git -C "$BASE_DIR" rev-parse --short HEAD) ($(git -C "$BASE_DIR" status --porcelain --untracked-files=no | wc -l) modified tracked file(s))"
    echo "  workers $WORKERS x 1 cpu, mem $MEM, time $TIME (no new unit in the last $RESERVE min)"
    [[ "$BIGW" -gt 0 ]] && echo "  big     $BIGW x 1 cpu, mem $BIGMEM: big-memory units first, then normal ones; re-run killed units"
    echo "  memory  $(( WORKERS * ${MEM%G} + BIGW * ${BIGMEM%G} ))G and $(( WORKERS + BIGW )) CPUs if all run at once"
    echo "  slurm   ${PART:+partition=$PART }${QOS:+qos=$QOS }${EXCL:+exclude=$EXCL}"
    if [[ "$DRY" -eq 1 ]]; then
        echo "  ** dry run: nothing submitted **"
        echo "sbatch ${COMMON[*]} -J cmp_${NAME}_prep -c 1 --mem 4G -t 00:30:00 --wrap \"$PREP_WRAP\""
        echo "sbatch ${COMMON[*]} -J cmp_${NAME}_work --array=0-$((WORKERS - 1)) -d afterok:<prep> -c 1 --mem $MEM -t $TIME --wrap \"$WORK_WRAP\""
        [[ "$BIGW" -gt 0 ]] && echo "sbatch ${COMMON[*]} -J cmp_${NAME}_big --array=0-$((BIGW - 1)) -d afterok:<prep> -c 1 --mem $BIGMEM -t $TIME --wrap \"$BIG_WRAP\""
        echo "sbatch ${COMMON[*]} -J cmp_${NAME}_fin -d afterany:<work>[:<big>] -c 1 --mem $FMEM -t $FTIME --wrap \"$FIN_WRAP\""
        exit 0
    fi

    mkdir -p "$ROOT/logs"
    [[ "$SPEC" -ef "$ROOT/campaign.yaml" ]] || cp "$SPEC" "$ROOT/campaign.yaml"
    {
        echo "==== submit $(date '+%F %T %Z') ===="
        echo "spec: $SPEC"
        echo "code: $(git -C "$BASE_DIR" rev-parse HEAD) in $BASE_DIR"
        git -C "$BASE_DIR" status --porcelain --untracked-files=no | sed 's/^/  modified: /'
        echo "workers=$WORKERS mem=$MEM big_workers=$BIGW big_mem=$BIGMEM time=$TIME reserve=${RESERVE}min partition=$PART qos=$QOS exclude=$EXCL"
    } >> "$ROOT/RUN_INFO.txt"

    PREP=$(sbatch "${COMMON[@]}" -J "cmp_${NAME}_prep" -c 1 --mem 4G -t 00:30:00 \
        -o "$ROOT/logs/prepare_%j.log" --wrap "$PREP_WRAP")
    BIG=""
    if [[ "$BIGW" -gt 0 ]]; then  # submitted first, so its workers start first
        BIG=$(sbatch "${COMMON[@]}" -J "cmp_${NAME}_big" --array=0-$((BIGW - 1)) -d "afterok:$PREP" \
            -c 1 --mem "$BIGMEM" -t "$TIME" -o "$ROOT/logs/bigworker_%A_%a.log" --wrap "$BIG_WRAP")
    fi
    WORK=$(sbatch "${COMMON[@]}" -J "cmp_${NAME}_work" --array=0-$((WORKERS - 1)) -d "afterok:$PREP" \
        -c 1 --mem "$MEM" -t "$TIME" -o "$ROOT/logs/worker_%A_%a.log" --wrap "$WORK_WRAP")
    FIN=$(sbatch "${COMMON[@]}" -J "cmp_${NAME}_fin" -d "afterany:$WORK${BIG:+:$BIG}" -c 1 --mem "$FMEM" -t "$FTIME" \
        -o "$ROOT/logs/finalize_%j.log" --wrap "$FIN_WRAP")
    echo "prep=$PREP work=$WORK${BIG:+ big=$BIG} fin=$FIN" | tee -a "$ROOT/RUN_INFO.txt"
    echo "$PREP $WORK $BIG $FIN" | tr -s ' ' > "$ROOT/JOBS.txt"
    echo "Submitted. Progress: ./campaign.sh status $ROOT   Result: $ROOT/STATUS.txt (+ COMPLETE)"
    ;;

status)
    ROOT=$(resolve_root "${1:-}")
    [[ -f "$ROOT/units_all.tsv" ]] || { echo "$ROOT: not prepared yet"; [[ -f "$ROOT/JOBS.txt" ]] && squeue -j "$(tr ' ' ',' < "$ROOT/JOBS.txt")" 2>/dev/null; exit 0; }
    TOTAL=$(( $(wc -l < "$ROOT/units_all.tsv") - 1 ))
    TODO=$(( $(wc -l < "$ROOT/manifest.tsv") - 1 ))
    echo "campaign root: $ROOT"
    printf '%-7s %-45s %s\n' runner design "done/expected"
    # expected per (runner, design) from units_all.tsv; done = parquet files present
    tail -n +2 "$ROOT/units_all.tsv" | cut -f2,5 | sort | uniq -c | while read -r n r d; do
        dir=$(find "$ROOT/$r/$d" -maxdepth 2 -type d -name 'T=*' 2>/dev/null | head -1 || true)
        k=0; [[ -n "$dir" ]] && k=$(find "$dir" -maxdepth 1 -name 'seed_*.parquet' 2>/dev/null | wc -l || true)
        printf '%-7s %-45s %d/%d\n' "$r" "$d" "$k" "$n"
    done
    # running = claims refreshed in the last 20 min whose run has not ended
    ACTIVE=0
    while read -r f; do
        [[ -e "$f.end" ]] || ACTIVE=$((ACTIVE + 1))
    done < <(find "$ROOT/claims" -type f -mmin -20 -regextype posix-extended -regex '.*/[0-9]+\.[0-9]+' 2>/dev/null)
    FAILED=$(find "$ROOT/failed" -type f ! -name '*.log' 2>/dev/null | wc -l)
    echo "units: $TOTAL in campaign, $TODO in this submission's manifest; running now: $ACTIVE; failed runs: $FAILED"
    [[ -f "$ROOT/COMPLETE" ]] && echo "COMPLETE ($(cat "$ROOT/COMPLETE"))"
    [[ -f "$ROOT/INCOMPLETE" ]] && echo "INCOMPLETE: $(cat "$ROOT/INCOMPLETE") -- see $ROOT/STATUS.txt"
    if [[ -f "$ROOT/JOBS.txt" ]]; then
        squeue -h -j "$(tr ' ' ',' < "$ROOT/JOBS.txt")" -o "%.12i %.18j %.8T %.10M %R" 2>/dev/null | \
            awk '{s[$3]++; if ($3!="RUNNING") l[$2" "$3" "$5]++} END {for (k in s) printf "jobs %s: %d\n", k, s[k]; for (k in l) print "  " k}'
    fi
    ;;

cancel)
    ROOT=$(resolve_root "${1:-}")
    [[ -f "$ROOT/JOBS.txt" ]] || die "$ROOT/JOBS.txt not found"
    scancel $(cat "$ROOT/JOBS.txt")
    echo "cancelled: $(cat "$ROOT/JOBS.txt")"
    ;;

*)
    sed -n '2,6p' "$0"; exit 1 ;;
esac
