#!/usr/bin/env bash
# Launch the Sonar dashboard
# Run from project root: bash scripts/start_dashboard.sh

cd "$(dirname "$0")/.." || exit 1

echo "Starting Sonar Dashboard..."
echo "If you see a different app (e.g. MedGemma), another Streamlit app is using that port."
echo "This dashboard will open on the next available port."
echo ""

python3 -m streamlit run scripts/dashboard.py --server.port 8505
