#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/checkpoints/hybrid/packages"
case "${1:-serve}" in
  fetch) exec .venv/bin/python scripts/hybrid/fetch.py ;;
  baseline) exec .venv/bin/python -u scripts/hybrid/benchmark.py ;;
  fields) exec .venv/bin/python -m keith_llm.facts ;;
  audit) exec .venv/bin/python scripts/hybrid/field_audit.py ;;
  expand) exec .venv/bin/python -u scripts/hybrid/expanded.py ;;
  quantities) exec .venv/bin/python -m keith_llm.quantities ;;
  books) shift; exec .venv/bin/python -m keith_llm.source_choice "$@" ;;
  monster-stats) exec .venv/bin/python -m keith_llm.monster_stats ;;
  campaign-review) shift; exec .venv/bin/python scripts/hybrid/campaign_review.py "$@" ;;
  selected-campaign) exec .venv/bin/python scripts/hybrid/selected_campaign.py ;;
  campaign-audit) exec .venv/bin/python scripts/hybrid/campaign_audit.py ;;
  controls) shift; exec .venv/bin/python -u scripts/hybrid/lookup_controls.py "$@" ;;
  qualify) exec .venv/bin/python -u scripts/hybrid/local.py --expanded --evaluate ;;
  preview) shift; exec .venv/bin/python -u scripts/hybrid/local.py --expanded --port 8766 "$@" ;;
  train) exec .venv/bin/python -u scripts/hybrid/train.py ;;
  compare) exec .venv/bin/python -u scripts/hybrid/local.py --evaluate ;;
  serve) exec .venv/bin/python -u scripts/hybrid/local.py ;;
  ollama) exec .venv/bin/python -m keith_llm.hybrid ;;
  *) echo "Expected fetch, baseline, train, compare, serve, ollama, fields, audit, expand, qualify, quantities, books, monster-stats, campaign-review, selected-campaign, campaign-audit, controls or preview" >&2; exit 2 ;;
esac
