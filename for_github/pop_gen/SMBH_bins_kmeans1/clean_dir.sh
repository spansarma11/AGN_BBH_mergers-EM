#!/bin/bash

set -e

BASE_DIR=$(pwd)

for dir1 in */; do

    cd "$dir1"
    echo "Running in $dir1"

    pwd

    for dir2 in */; do
        rm -rf "$dir2"
    done

    cd "$BASE_DIR"

    pwd

done

echo "All runs completed!"
