#!/usr/bin/env bash
# 批量克隆六组中文优先教材和十组实践源码，保持上游独立 Git 仓库。
# 输入：可选目标目录、--dry-run、--full；输出：本地源码及 commit 报告。
# 不安装依赖，不运行训练，不覆盖已有仓库。
# Usage: bash scripts/clone_llm_references.sh [--dry-run] [--full] [--migrate] [destination]
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
dry_run=0
full_history=0
migrate=0
positional=0
for argument in "$@"; do
  case "$argument" in
    --dry-run) dry_run=1 ;;
    --full) full_history=1 ;;
    --migrate) migrate=1 ;;
    -h|--help)
      printf '%s\n' 'Usage: bash scripts/clone_llm_references.sh [--dry-run] [--full] [--migrate] [destination]' \
        'Default destination: repository root. --migrate moves legacy project directories without overwriting.'
      exit 0 ;;
    -*) printf 'Unknown option: %s\n' "$argument" >&2; exit 2 ;;
    *) if [[ "$positional" -ne 0 ]]; then printf 'Only one destination is allowed.\n' >&2; exit 2; fi
       root="$argument"; positional=1 ;;
  esac
done

if [[ "$dry_run" -eq 0 ]]; then
  command -v git >/dev/null || { printf 'git is required.\n' >&2; exit 1; }
  mkdir -p "$root"
  root="$(cd "$root" && pwd -P)"
  # 新版 books/ 和 projects/ 已包含受 Git 管理的 README。
  # 先检查旧版各项目目录是否与新位置冲突，再显式迁移；保留本地修改。
  shopt -s nullglob dotglob
  for category in books projects; do
    legacy="$root/references/$category"
    if [[ ! -e "$legacy" && ! -L "$legacy" ]]; then continue; fi
    if [[ ! -d "$legacy" || -L "$legacy" || -L "$root/$category" || ( -e "$root/$category" && ! -d "$root/$category" ) ]]; then
      printf 'Unsafe migration path: %s; left untouched.\n' "$legacy" >&2
      exit 1
    fi
    for source in "$legacy"/*; do
      destination="$root/$category/${source##*/}"
      if [[ "$migrate" -ne 1 || ! -d "$source" || -L "$source" || -e "$destination" || -L "$destination" ]]; then
        printf 'Legacy path: %s; move manually or use --migrate with no target conflict.\n' "$source" >&2
        exit 1
      fi
    done
  done
  if [[ "$migrate" -eq 1 ]]; then
    for category in books projects; do
      for source in "$root/references/$category"/*; do
        mkdir -p "$root/$category"
        mv "$source" "$root/$category/${source##*/}"
      done
    done
  fi
  shopt -u nullglob dotglob
  report="$(mktemp "$root/.clone-report.XXXXXX")"
  trap 'rm -f "$report"' EXIT
  printf 'status\tpath\tremote\tcommit\n' > "$report"
fi

# Large LFS files can be fetched explicitly later, in the relevant repo.
export GIT_LFS_SKIP_SMUDGE=1
export GIT_TERMINAL_PROMPT=0
success=0
failed=0
planned=0

# 参数：相对目标路径、owner/repo、是否初始化子模块；逐个克隆并记录状态。
# 已存在的匹配仓库保持原样，错误记录到报告并继续后续仓库。
clone_repository() {
  local relative_path="$1" repository="$2" needs_submodules="${3:-no}"
  local destination="$root/$relative_path" remote="https://github.com/$repository.git"
  local status="cloned" commit="" origin=""
  local -a clone_arguments
  clone_arguments=(clone)
  if [[ "$full_history" -eq 0 ]]; then clone_arguments+=(--depth 1); fi
  planned=$((planned+1))
  if [[ "$dry_run" -eq 1 ]]; then
    printf '%02d  %-65s %s\n' "$planned" "$relative_path" "$remote"
    return 0
  fi

  printf '\n[%02d] %s\n' "$planned" "$relative_path"
  if [[ -e "$destination" || -L "$destination" ]]; then
    # Existing worktrees are never overwritten, reset, or pulled automatically.
    if [[ -e "$destination/.git" ]] && origin="$(git -C "$destination" remote get-url origin 2>/dev/null)" && \
       [[ "${origin%.git}" == "${remote%.git}" || "${origin%.git}" == "git@github.com:$repository" || "${origin%.git}" == "ssh://git@github.com/$repository" ]]; then
      status="existing"
    else
      printf '  ERROR: existing path is not a matching clone; left untouched.\n' >&2
      status="conflict"
    fi
  else
    mkdir -p "$(dirname "$destination")"
    if ! git "${clone_arguments[@]}" "$remote" "$destination"; then
      status="clone_failed"
    fi
  fi

  if [[ "$status" == "cloned" || "$status" == "existing" ]]; then
    if [[ "$needs_submodules" == "yes" && "$status" == "cloned" ]]; then
      # EasyRL has an additional repository containing its practical exercises.
      if ! git -C "$destination" submodule update --init --recursive; then
        status="submodule_failed"
      fi
    fi
    commit="$(git -C "$destination" rev-parse HEAD 2>/dev/null || true)"
    if [[ -z "$commit" ]]; then status="invalid_head"; fi
  fi
  case "$status" in
    cloned|existing) success=$((success+1)); printf '  OK (%s): %s\n' "$status" "$commit" ;;
    *) failed=$((failed+1)); printf '  FAILED (%s)\n' "$status" >&2 ;;
  esac
  printf '%s\t%s\t%s\t%s\n' "$status" "$relative_path" "$remote" "$commit" >> "$report"
}

# Six textbook groups. Chinese translations plus original code where appropriate.
clone_repository books/01_llms_from_scratch/zh MLNLP-World/LLMs-from-scratch-CN
clone_repository books/01_llms_from_scratch/upstream rasbt/LLMs-from-scratch
clone_repository books/02_happy_llm datawhalechina/happy-llm
clone_repository books/03_reasoning_from_scratch/zh MLNLP-World/reasoning-from-scratch-CN
clone_repository books/03_reasoning_from_scratch/upstream rasbt/reasoning-from-scratch
clone_repository books/04_rlhf_book/zh jweihe/RLHF-book-Chinese
clone_repository books/04_rlhf_book/upstream natolambert/rlhf-book
clone_repository books/05_easy_rl datawhalechina/easy-rl yes
clone_repository books/06_d2l_zh d2l-ai/d2l-zh

# Ten hands-on project groups. CS336 and OLMo require multiple repositories.
clone_repository projects/01_minimind jingyaogong/minimind
clone_repository projects/02_cs336/lectures stanford-cs336/lectures
clone_repository projects/02_cs336/assignment1_basics stanford-cs336/assignment1-basics
clone_repository projects/02_cs336/assignment2_systems stanford-cs336/assignment2-systems
clone_repository projects/02_cs336/assignment3_scaling stanford-cs336/assignment3-scaling
clone_repository projects/02_cs336/assignment4_data stanford-cs336/assignment4-data
clone_repository projects/02_cs336/assignment5_alignment stanford-cs336/assignment5-alignment
clone_repository projects/03_nanochat karpathy/nanochat
clone_repository projects/04_smollm huggingface/smollm
clone_repository projects/05_olmo/olmo allenai/OLMo
clone_repository projects/05_olmo/olmo_core allenai/OLMo-core
clone_repository projects/05_olmo/dolma allenai/dolma
clone_repository projects/05_olmo/open_instruct allenai/open-instruct
clone_repository projects/06_marin marin-community/marin
clone_repository projects/07_datatrove huggingface/datatrove
clone_repository projects/08_llm_c karpathy/llm.c
clone_repository projects/09_open_r1 huggingface/open-r1
clone_repository projects/10_verl verl-project/verl

if [[ "$dry_run" -eq 1 ]]; then
  printf '\nPlanned: %d repositories (plus EasyRL submodule).\n' "$planned"
  exit 0
fi
mv -f "$report" "$root/clone_report.tsv"
trap - EXIT
printf '\nRepositories: %d total, %d cloned/existing, %d failed.\nReport: %s/clone_report.tsv\n' "$planned" "$success" "$failed" "$root"
printf '%s\n' 'No training dependencies, datasets, or model weights were automatically installed.'
if [[ "$failed" -ne 0 ]]; then exit 1; fi
