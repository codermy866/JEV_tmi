#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash reproduce_structured.sh
