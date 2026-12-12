#!/bin/bash

set -e

BASE_DIR=$(pwd)

echo "Running in $dir"

pwd

echo "Running Wind Outflow Props"

python smbh_bins_em_outflow_props.py

echo "Completed Wind Outflow Props"

echo "Running Jet Head Props"

python smbh_bins_em_jet_head_props.py

echo "All runs completed!"
