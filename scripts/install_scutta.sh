#!/data/data/com.termux/files/usr/bin/bash
# Install scutta (pure-Rust CSG engine) locally and expose it as `scutta`.
# Usage: bash scripts/install_scutta.sh
set -euo pipefail

PREFIX="${HOME}/scutta-pkg"
BIN_DIR="${HOME}/bin"

mkdir -p "${PREFIX}" "${BIN_DIR}"
npm install --prefix "${PREFIX}" sculta-3d

cat > "${BIN_DIR}/scutta" <<EOF
#!/data/data/com.termux/files/usr/bin/bash
exec node ${PREFIX}/node_modules/sculta-3d/bin/sculta.mjs "\$@"
EOF
chmod +x "${BIN_DIR}/scutta"

echo "installed scutta: ${BIN_DIR}/scutta"
"${BIN_DIR}/scutta" --version