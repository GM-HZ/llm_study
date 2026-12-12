#!/usr/bin/env bash
# 按目标获取教材和实践源码。迁移、列计划和下载由调用者显式选择。
# 顺序处理选中的仓库，逐项写入状态与 HEAD，可重试失败项。
set -euo pipefail

usage() {
  printf '%s\n' \
    'Usage: bash scripts/clone_llm_references.sh [--dry-run] [--full] (--target PATH | --all) [destination]' \
    '       bash scripts/clone_llm_references.sh --dry-run' \
    '       bash scripts/clone_llm_references.sh --migrate [destination]' \
    '--target PATH selects an exact catalog path or a group, e.g. projects/01_minimind or projects/02_cs336.'
}

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
dry_run=0
full_history=0
migrate=0
all=0
target=""
positional=0
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --dry-run) dry_run=1 ;;
    --full) full_history=1 ;;
    --migrate) migrate=1 ;;
    --all) all=1 ;;
    --target)
      if [[ -n "$target" || "${2:-}" != books/* && "${2:-}" != projects/* ]]; then
        printf 'Specify one --target with a catalog path under books/ or projects/.\n' >&2
        exit 2
      fi
      target="${2%/}"
      shift ;;
    -h|--help) usage; exit 0 ;;
    -*) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    *) if [[ "$positional" -ne 0 ]]; then printf 'Only one destination is allowed.\n' >&2; exit 2; fi
       root="$1"; positional=1 ;;
  esac
  shift
done

if [[ "$all" -eq 1 && -n "$target" ]] || \
   [[ "$migrate" -eq 1 && ( "$all" -eq 1 || -n "$target" || "$dry_run" -eq 1 || "$full_history" -eq 1 ) ]]; then
  usage >&2
  exit 2
fi
if [[ "$migrate" -eq 0 && "$all" -eq 0 && "$dry_run" -eq 0 && -z "$target" ]]; then
  usage
  exit 0
fi

if [[ "$migrate" -eq 1 ]]; then
  # 先检查所有旧目录是否存在迁移冲突，再移动并保留本地修改。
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
      if [[ ! -d "$source" || -L "$source" || -e "$destination" || -L "$destination" ]]; then
        printf 'Legacy path: %s; migration conflict; left untouched.\n' "$source" >&2
        exit 1
      fi
    done
  done
  for category in books projects; do
    for source in "$root/references/$category"/*; do
      mkdir -p "$root/$category"
      mv "$source" "$root/$category/${source##*/}"
    done
  done
  exit 0
fi

# 报告在首个匹配项开始前创建，每处理完一项就写入一行。退出时发布，
# 因此 Ctrl-C 也能保留已完成项。临时路径同时显示在终端，便于运行中查看。
report=""
start_report() {
  command -v git >/dev/null || { printf 'git is required.\n' >&2; exit 1; }
  mkdir -p "$root"
  root="$(cd -- "$root" && pwd -P)"
  if [[ -L "$root/clone_report.tsv" || -d "$root/clone_report.tsv" ]]; then
    printf 'Report path is a symlink or directory: %s/clone_report.tsv\n' "$root" >&2
    exit 1
  fi
  report="$(mktemp "$root/.clone-report.XXXXXX")"
  trap 'mv -f "$report" "$root/clone_report.tsv" || { printf "Report retained at %s\n" "$report" >&2; exit 1; }' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  printf 'status\tpath\tremote\tcommit\n' > "$report"
  printf 'Writing report to %s\n' "$report"
}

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
  local remote="https://github.com/$repository.git"
  if [[ -n "$target" && "$relative_path" != "$target" && "$relative_path" != "$target/"* ]]; then
    return 0
  fi
  local status="cloned" commit="" origin="" submodules=""
  local -a clone_arguments
  clone_arguments=(clone)
  if [[ "$full_history" -eq 0 ]]; then clone_arguments+=(--depth 1); fi
  planned=$((planned+1))
  if [[ "$dry_run" -eq 1 ]]; then
    printf '%02d  %-65s %s\n' "$planned" "$relative_path" "$remote"
    return 0
  fi

  if [[ -z "$report" ]]; then start_report; fi
  local destination="$root/$relative_path"
  printf '\n[%02d] %s\n' "$planned" "$relative_path"
  if [[ -e "$destination" || -L "$destination" ]]; then
    # Existing worktrees are never overwritten, reset, or pulled automatically.
    if [[ -e "$destination/.git" ]] && origin="$(git -C "$destination" config --local --get remote.origin.url 2>/dev/null)" && \
       [[ "${origin%.git}" == "${remote%.git}" || "${origin%.git}" == "git@github.com:$repository" || "${origin%.git}" == "ssh://git@github.com/$repository" ]]; then
      status="existing"
    else
      printf '  ERROR: existing path is not a matching clone; left untouched.\n' >&2
      status="conflict"
    fi
  else
    if ! mkdir -p "$(dirname "$destination")"; then
      status="directory_failed"
    elif ! git "${clone_arguments[@]}" "$remote" "$destination"; then
      status="clone_failed"
    fi
  fi

  if [[ "$status" == "cloned" || "$status" == "existing" ]]; then
    commit="$(git -C "$destination" rev-parse HEAD 2>/dev/null || true)"
    if [[ -z "$commit" ]]; then
      status="invalid_head"
    elif [[ "$needs_submodules" == "yes" ]]; then
      # 状态以 "-" 开头表示尚未初始化。全部已初始化时跳过更新。
      if ! submodules="$(git -C "$destination" submodule status --recursive)"; then
        status="submodule_failed"
      elif [[ "$submodules" == -* || "$submodules" == *$'\n-'* ]]; then
        if ! git -C "$destination" submodule update --init --recursive --checkout; then
          status="submodule_failed"
        fi
      fi
    fi
  fi
  case "$status" in
    cloned|existing) success=$((success+1)); printf '  OK (%s): %s\n' "$status" "$commit" ;;
    *) failed=$((failed+1)); printf '  FAILED (%s). Retry target: %s\n' "$status" "$relative_path" >&2 ;;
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

if [[ "$planned" -eq 0 ]]; then
  printf 'Unknown target: %s. Use --dry-run to list the catalog.\n' "$target" >&2
  exit 2
fi
if [[ "$dry_run" -eq 1 ]]; then
  printf '\nPlanned: %d repositories.\n' "$planned"
  exit 0
fi
printf '\nRepositories: %d total, %d cloned/existing, %d failed.\nReport: %s/clone_report.tsv\n' "$planned" "$success" "$failed" "$root"
printf '%s\n' 'No training dependencies, datasets, or model weights were automatically installed.'
if [[ "$failed" -ne 0 ]]; then exit 1; fi
