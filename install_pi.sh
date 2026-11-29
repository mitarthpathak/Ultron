#!/usr/bin/env bash
# Set up Desk Ultron on a Raspberry Pi (64-bit Raspberry Pi OS) or any Debian/Ubuntu machine.
#
#   cd ~/Ultron && ./install_pi.sh             # install everything, then start it by hand (README step 4-5)
#   cd ~/Ultron && ./install_pi.sh --services  # ...and start Ultron at every boot
#
# It installs system packages, builds llama.cpp, downloads and checks the model, makes a
# Python environment for the voice loop and downloads a Piper voice. Running it again is
# safe: finished steps are skipped (llama.cpp is updated and rebuilt).
#
# Settings, as environment variables (defaults in brackets):
#   CRISIS_LINE   your country's crisis line, as it should be spoken, e.g. "988" [none: asks you to set it]
#   MODEL         where the model goes                [~/ultron-q4_k_m.gguf]
#   LLAMA_DIR     where llama.cpp goes                [~/llama.cpp]
#   VENV          the voice loop's Python environment [~/ultron-venv]
#   VOICES, VOICE the Piper voice                     [~/ultron-voices, en_US-ryan-medium]
#   MODEL_REPO    where to download the model from    [this project's GitHub repository]
#   SKIP_APT=1    don't install system packages
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-$HOME/ultron-q4_k_m.gguf}"
MODEL_SHA256="922ca62765debb6be80936195095b9d5805ae19dc6b0b2eb0f88741923a3fe7d"
MODEL_REPO="${MODEL_REPO:-https://github.com/mitarthpathak/Ultron}"
MODEL_BRANCH="${MODEL_BRANCH:-bigfile-transfer}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
VENV="${VENV:-$HOME/ultron-venv}"
VOICES="${VOICES:-$HOME/ultron-voices}"
VOICE="${VOICE:-en_US-ryan-medium}"
SERVICES=0

for arg in "$@"; do
    case "$arg" in
        --services) SERVICES=1 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "Unknown option: $arg (try --help)" >&2; exit 2 ;;
    esac
done

step() { printf '\n== %s\n' "$*"; }
SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"

if [ "${SKIP_APT:-0}" != 1 ]; then
    step "System packages"
    $SUDO apt-get update
    $SUDO apt-get install -y git cmake build-essential sox libsox-fmt-all libportaudio2 python3-venv
fi

step "llama.cpp in $LLAMA_DIR"
if [ ! -d "$LLAMA_DIR/.git" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
else
    git -C "$LLAMA_DIR" pull --ff-only || echo "  couldn't update llama.cpp; building what's there"
fi
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_DIR/build" --config Release -j "$(nproc)" --target llama-server

step "The model: $MODEL"
model_ok() { [ -f "$MODEL" ] && echo "$MODEL_SHA256  $MODEL" | sha256sum -c --status; }
if model_ok; then
    echo "  already here and the checksum matches"
else
    tmp="$(mktemp -d "$(dirname "$MODEL")/ultron-model.XXXXXX")"
    trap 'rm -rf "$tmp"' EXIT
    echo "  downloading about 2.5 GB from the $MODEL_BRANCH branch..."
    git clone --branch "$MODEL_BRANCH" --single-branch --depth 1 "$MODEL_REPO" "$tmp/repo"
    cat "$tmp"/repo/parts/ultron-q4_k_m.gguf.part_* > "$tmp/model.gguf"
    mv "$tmp/model.gguf" "$MODEL"
    rm -rf "$tmp"
    trap - EXIT
    model_ok || { echo "  the model's checksum doesn't match; delete $MODEL and run this again" >&2; exit 1; }
    echo "  checksum OK"
fi

step "Python environment for the voice loop: $VENV"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip >/dev/null
"$VENV/bin/pip" install -q -r "$REPO_DIR/requirements.txt"

step "Piper voice: $VOICE"
if [ -f "$VOICES/$VOICE.onnx" ] && [ -f "$VOICES/$VOICE.onnx.json" ]; then
    echo "  already here"
else
    mkdir -p "$VOICES"
    "$VENV/bin/python" -m piper.download_voices --download-dir "$VOICES" "$VOICE"
fi

step "Crisis line"
ENV_FILE="$HOME/.config/ultron.env"
mkdir -p "$(dirname "$ENV_FILE")"
if [ -n "${CRISIS_LINE:-}" ]; then
    printf 'ULTRON_CRISIS_LINE="%s"\n' "${CRISIS_LINE//\"/}" > "$ENV_FILE"
    echo "  saved to $ENV_FILE"
elif grep -q '^ULTRON_CRISIS_LINE=' "$ENV_FILE" 2>/dev/null; then
    echo "  using $(grep '^ULTRON_CRISIS_LINE=' "$ENV_FILE")"
else
    echo "  NOT SET. Put your country's crisis line in $ENV_FILE, written the way it should be spoken:"
    echo "    ULTRON_CRISIS_LINE=\"988\""
    echo "  Until then the safety message says \"a crisis line\" instead of a number."
fi

if [ "$SERVICES" = 1 ]; then
    step "Services (start at boot)"
    units="$HOME/.config/systemd/user"
    mkdir -p "$units"
    for name in ultron-llama ultron-voice; do
        sed -e "s|@LLAMA_DIR@|$LLAMA_DIR|g" -e "s|@MODEL@|$MODEL|g" -e "s|@REPO_DIR@|$REPO_DIR|g" \
            -e "s|@VENV@|$VENV|g" -e "s|@VOICES@|$VOICES|g" -e "s|@VOICE@|$VOICE|g" \
            "$REPO_DIR/systemd/$name.service" > "$units/$name.service"
    done
    systemctl --user daemon-reload
    systemctl --user enable --now ultron-llama.service ultron-voice.service
    # without this, user services only run while you're logged in
    $SUDO loginctl enable-linger "$(id -un)"
    echo "  started. Logs: journalctl --user -u ultron-voice -f"
fi

step "Done"
cat <<EOF
Start the brain:
  $LLAMA_DIR/build/bin/llama-server -m $MODEL --chat-template-file $REPO_DIR/ultron_chat_template.jinja -c 2048 -t 4 -np 1 -fa on -ctk q8_0 -ctv q8_0 --cache-ram 0 --cache-reuse 32 --port 8080
Then, in another terminal, the voice:
  $VENV/bin/python $REPO_DIR/ultron_voice.py --voice $VOICES/$VOICE.onnx
(Or run ./install_pi.sh --services once, and both start at every boot.)
EOF
