#!/bin/bash

set -e

BASE_DIR=$(pwd)

for dir in */; do
echo "Running in $dir"

cd "$dir"

pwd

python mcfacts_sim.py --fname-ini model_choice.ini --seed 3456789108 || echo "Failed in $dir"

cd "$BASE_DIR"

pwd

done

echo "All runs completed!"
