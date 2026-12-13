#!/bin/sh
# NeuroMesh launcher - one-line installer for macOS / Linux (served by the pool Worker, which fills in its origin).
#   curl -fsSL __NEUROMESH_ORIGIN__/install.sh | sh
# Installs into ~/.neuromesh/app: a portable Node.js (only if Node 22+ is missing; SHA-256 checked against
# nodejs.org) and the launcher bundle, adds ~/.local/bin/neuromesh, then starts the launcher. No sudo needed.
set -eu
ORIGIN='__NEUROMESH_ORIGIN__'
DIR="${NEUROMESH_APP_DIR:-$HOME/.neuromesh/app}"
mkdir -p "$DIR"

node_ok() {
  command -v "$1" >/dev/null 2>&1 || return 1
  major=$("$1" -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)
  [ "$major" -ge 22 ]
}

NODE=node
if ! node_ok node; then
  NODE="$DIR/node/bin/node"
  if ! node_ok "$NODE"; then
    case "$(uname -s)" in Darwin) os=darwin ;; Linux) os=linux ;; *) echo "unsupported OS: $(uname -s)" >&2; exit 1 ;; esac
    case "$(uname -m)" in x86_64 | amd64) arch=x64 ;; arm64 | aarch64) arch=arm64 ;; *) echo "unsupported CPU: $(uname -m)" >&2; exit 1 ;; esac
    echo "Node.js (portable) をダウンロードしています..."
    base=https://nodejs.org/dist/latest-v24.x
    line=$(curl -fsSL "$base/SHASUMS256.txt" | grep "node-v[0-9.]*-$os-$arch.tar.gz\$" | head -n 1)
    [ -n "$line" ] || { echo "Node.js の配布ファイルが見つかりません" >&2; exit 1; }
    sum=$(echo "$line" | awk '{print $1}')
    file=$(echo "$line" | awk '{print $2}')
    curl -fsSLo "$DIR/$file" "$base/$file"
    if command -v sha256sum >/dev/null 2>&1; then got=$(sha256sum "$DIR/$file" | awk '{print $1}'); else got=$(shasum -a 256 "$DIR/$file" | awk '{print $1}'); fi
    [ "$got" = "$sum" ] || { rm -f "$DIR/$file"; echo "Node.js のチェックサムが一致しません" >&2; exit 1; }
    rm -rf "$DIR/node"
    mkdir -p "$DIR/node"
    tar -xzf "$DIR/$file" -C "$DIR/node" --strip-components 1
    rm -f "$DIR/$file"
  fi
fi

echo "NeuroMesh ランチャーをダウンロードしています..."
curl -fsSLo "$DIR/neuromesh-worker.mjs" "$ORIGIN/neuromesh-worker.mjs"

mkdir -p "$HOME/.local/bin"
cat > "$HOME/.local/bin/neuromesh" <<EOF
#!/bin/sh
exec "$NODE" "$DIR/neuromesh-worker.mjs" --server "$ORIGIN" "\$@"
EOF
chmod +x "$HOME/.local/bin/neuromesh"
echo "次回からは「neuromesh」で起動できます（~/.local/bin が PATH にない場合は ~/.local/bin/neuromesh）。"

echo "ランチャーを起動します（Ctrl+C で停止）..."
exec "$NODE" "$DIR/neuromesh-worker.mjs" --server "$ORIGIN" </dev/null
