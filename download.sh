#!/bin/bash
set -e

if [ -z "$1" ]; then
  echo "Usage: $0 <relative_path_from_src>"
  exit 1
fi

DEST="$HOME/Documents/ITU/res_proj/cloned_src/$1"
mkdir -p "$(dirname "$DEST")"

echo "Downloading $1..."
scp -r "mariu@hpc.itu.dk:/home/research_project/src/$1" "$(dirname "$DEST")/"