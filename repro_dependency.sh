# Source from bash. This helper never clears or replaces the caller's manifest.
# A requested ref applies to both a new clone and an existing clean checkout.
clone_dependency() {
  local url=$1 name=$2 ref=$3 manifest=$4 sha top origin state submodules subsha subpath rest
  [[ $name =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "Invalid dependency name" >&2; return 1; }
  [[ $ref != -* && $ref != *$'\n'* ]] || { echo "Invalid dependency ref: $name" >&2; return 1; }
  if [[ ${QPBENCH_REQUIRE_LOCK:-0} == 1 && ! $ref =~ ^[0-9a-fA-F]{40}$ ]]; then
    echo "Strict build requires a full commit SHA: $name" >&2; return 1
  fi
  if [[ ! -e $name ]]; then
    git clone --no-recurse-submodules "$url" "$name" || return
  fi
  top=$(git -C "$name" rev-parse --show-toplevel) || return
  [[ $top == "$(cd "$name" && pwd -P)" ]] || { echo "Not a dependency repository: $name" >&2; return 1; }
  origin=$(git -C "$name" config --get remote.origin.url) || return
  [[ $origin == "$url" ]] || { echo "Unexpected dependency origin: $name" >&2; return 1; }
  state=$(git -C "$name" status --porcelain --untracked-files=all) || return
  [[ -z $state ]] || { echo "Refusing to change a dirty dependency: $name" >&2; return 1; }
  if [[ -n $ref ]]; then
    if [[ $ref =~ ^[0-9a-fA-F]{40}$ ]] && sha=$(git -C "$name" rev-parse --verify "$ref^{commit}" 2>/dev/null); then
      :
    else
      git -C "$name" fetch --no-tags origin "$ref" || return
      sha=$(git -C "$name" rev-parse --verify 'FETCH_HEAD^{commit}') || return
    fi
    if [[ $ref =~ ^[0-9a-fA-F]{40}$ && $sha != $(printf '%s' "$ref" | tr '[:upper:]' '[:lower:]') ]]; then
      echo "Requested SHA is not the resolved commit: $name" >&2; return 1
    fi
    git -C "$name" checkout --quiet --detach "$sha" || return
  fi
  # These two optional gitlinks are not compiled by this benchmark: qpmad
  # documentation and qpOASES's MUMPS alternative (the dense build uses
  # SOLVER_NONE). Record their exact status. Reject a new or modified gitlink.
  submodules=$(git -C "$name" submodule status --recursive) || return
  if [[ -n $submodules ]]; then
    while read -r subsha subpath rest; do
      [[ ( $name == qpmad && $subpath == doc/gh-pages || $name == qpOASES && $subpath == external/ThirdParty-Mumps ) && $subsha =~ ^-?[0-9a-f]{40}$ ]] || {
        echo "Dependency submodules need explicit locking: $name/$subpath" >&2; return 1;
      }
    done <<< "$submodules"
  fi
  state=$(git -C "$name" status --porcelain --untracked-files=all) || return
  [[ -z $state ]] || { echo "Dependency is not clean after checkout: $name" >&2; return 1; }
  sha=$(git -C "$name" rev-parse --verify 'HEAD^{commit}') || return
  printf '%s %s\n' "$name" "$sha" >> "$manifest"
}
