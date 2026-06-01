#!/usr/bin/env bash

set -euo pipefail

YES=0
if [[ "${1:-}" == "--yes" || "${1:-}" == "-y" ]]; then
  YES=1
fi

PATTERN='^(ddm_over|ddm_focu|ddm_focus|ddm_step1)'
declare -A JOBS=()

while IFS='|' read -r jobid name state runtime reason; do
  [[ -z "${jobid}" ]] && continue
  if [[ "${name}" =~ ${PATTERN} ]]; then
    base="${jobid%%_*}"
    base="${base%%[*}"
    JOBS["${base}"]="${name}|${state}|${runtime}|${reason}"
  fi
done < <(squeue -h -u "${USER}" -o "%i|%j|%T|%M|%R")

if [[ "${#JOBS[@]}" -eq 0 ]]; then
  echo "No DDM sweep jobs found for user ${USER}."
  exit 0
fi

echo "DDM sweep jobs found:"
for job in "${!JOBS[@]}"; do
  IFS='|' read -r name state runtime reason <<< "${JOBS[$job]}"
  printf "  %s  %-10s  %-8s  %-10s  %s\n" "${job}" "${name}" "${state}" "${runtime}" "${reason}"
done | sort -n

if [[ "${YES}" -ne 1 ]]; then
  echo
  echo "Dry run only. Re-run with --yes to cancel these jobs."
  echo "Euler tunnel jobs such as euler-tu are intentionally not matched."
  exit 0
fi

echo
for job in "${!JOBS[@]}"; do
  echo "scancel ${job}"
  scancel "${job}"
done
