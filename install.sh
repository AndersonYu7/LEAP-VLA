#!/usr/bin/env bash
# LEAP-VLA installer. Run from the repo root inside an activated Python 3.10 environment:
#
#     conda create -n leap_vla python=3.10 -y && conda activate leap_vla
#     bash install.sh base           # PyTorch + LEAP-VLA (training / inference)
#
# Benchmarks each need their own environment (they install conflicting simulator packages).
# Clone the simulator first (git steps are listed in docs/), then:
#
#     bash install.sh libero         # base + LIBERO           (docs/LIBERO.md)
#     bash install.sh libero_plus    # base + LIBERO-plus      (docs/LIBERO_PLUS.md)
#     bash install.sh calvin         # base + CALVIN           (docs/CALVIN.md)
#
# Simulator locations can be overridden: LIBERO_DIR, LIBERO_PLUS_DIR, CALVIN_DIR.
set -euo pipefail

TARGET="${1:-}"
REPO="$(cd "$(dirname "$0")" && pwd)"
LIBERO_DIR="${LIBERO_DIR:-$REPO/LIBERO}"
LIBERO_PLUS_DIR="${LIBERO_PLUS_DIR:-$REPO/LIBERO-plus}"
CALVIN_DIR="${CALVIN_DIR:-$REPO/calvin}"

usage() { sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }

require_dir() {  # require_dir <dir> <what> <doc>
    if [ ! -d "$1" ]; then
        echo "error: $2 not found at '$1' - clone it first (see $3)." >&2
        exit 1
    fi
}

install_base() {
    echo "==> [base] PyTorch 2.5.1 (cu121)"
    pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    echo "==> [base] LEAP-VLA (editable)"
    pip install -e "$REPO"
}

sim_deps() {  # simulator packages shared by LIBERO and LIBERO-plus
    pip install robosuite==1.4.1 mujoco==3.5.0 bddl==3.6.0 easydict==1.13 cloudpickle \
        gym==0.26.2 future "imageio[ffmpeg]"
}

install_libero() {
    require_dir "$LIBERO_DIR" "LIBERO" "docs/LIBERO.md"
    echo "==> [libero] LIBERO package + simulator dependencies"
    pip install -e "$LIBERO_DIR" --config-settings editable_mode=compat
    sim_deps
}

install_libero_plus() {
    require_dir "$LIBERO_PLUS_DIR" "LIBERO-plus" "docs/LIBERO_PLUS.md"
    echo "==> [libero_plus] LIBERO-plus package + simulator dependencies"
    pip install -e "$LIBERO_PLUS_DIR" --config-settings editable_mode=compat
    sim_deps
    pip install Wand==0.7.2 scikit-image==0.25.2   # Wand needs ImageMagick (libMagickWand)
    if [ ! -d "$LIBERO_PLUS_DIR/libero/libero/assets" ]; then
        echo "note: LIBERO-plus assets missing - unzip assets.zip from" \
             "https://huggingface.co/datasets/Sylvest/LIBERO-plus into $LIBERO_PLUS_DIR/libero/libero/"
    fi
}

install_calvin() {
    require_dir "$CALVIN_DIR/calvin_env/tacto" "CALVIN (with submodules)" "docs/CALVIN.md"
    echo "==> [calvin] build tools"
    pip install wheel cmake==3.18.4.post1 setuptools==57.5.0
    pip install pyhash==0.9.3 MulticoreTSNE==0.1 --no-build-isolation
    echo "==> [calvin] pinned dependencies"
    pip install -r "$REPO/experiments/robot/calvin/calvin_requirements.txt"
    echo "==> [calvin] CALVIN packages (editable, without their outdated dependency pins)"
    for d in "$CALVIN_DIR/calvin_env/tacto" "$CALVIN_DIR/calvin_env" "$CALVIN_DIR/calvin_models"; do
        pip install --no-deps -e "$d" --config-settings editable_mode=compat
    done
    echo "Before evaluating, run:  export CALVIN_ROOT=$CALVIN_DIR"
}

case "$TARGET" in
    base)        install_base ;;
    libero)      install_base; install_libero ;;
    libero_plus) install_base; install_libero_plus ;;
    calvin)      install_base; install_calvin ;;
    *)           usage ;;
esac
echo "==> install.sh $TARGET: done"
