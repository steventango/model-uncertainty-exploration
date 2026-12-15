#!/usr/bin/env bash
# Python + mujoco-py 2.1.2.14 + MuJoCo 2.1.0: the engine D4RL was recorded with,
# for environments/d4rl_remote.py (runs as a subprocess; not imported by main).
#
# Physics-only build: mujoco-py is linked against libmujoco210nogl.so with its
# dummy GL shim and stubs for the 27 rendering/UI functions (mjr_*, mjui_*; they
# abort if called), so it needs no OSMesa/GL/GLEW, which clusters often lack.
# Needs: uv, gcc, curl. patchelf comes from PyPI.
set -euo pipefail
VENV=${D4RL_MUJOCO_PY_VENV:-$HOME/.venvs/d4rl-mujoco-py}
MUJOCO=${MUJOCO_PY_MUJOCO_PATH:-$HOME/.mujoco/mujoco210}

if [ ! -d "$MUJOCO/bin" ]; then
  mkdir -p "$(dirname "$MUJOCO")"
  curl -sSfL https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz \
    | tar xz -C "$(dirname "$MUJOCO")"
fi
uv venv -q --allow-existing -p 3.10 "$VENV"
# mujoco-py's build strips the rpath to gcc's libgomp; hosts without a system
# libgomp (e.g. Rocky) find this copy on the server's LD_LIBRARY_PATH.
[ -e "$MUJOCO/bin/libgomp.so.1" ] || cp -L "$(${CC:-gcc} -print-file-name=libgomp.so.1)" "$MUJOCO/bin/"
VIRTUAL_ENV=$VENV uv pip install -q --link-mode=copy --reinstall-package mujoco-py \
  "mujoco-py==2.1.2.14" "cython<3" "numpy<1.24" patchelf
PKG=$("$VENV/bin/python" -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("mujoco_py").origin))')
rm -rf "$PKG"/generated/_pyxbld_* "$PKG"/generated/*linuxcpu*

cat > "$PKG/gl/mjr_stubs.c" <<'C'
/* Physics-only build: rendering/UI entry points cymj references but
 * libmujoco210nogl.so does not provide. Never called for simulation. */
#include <stdio.h>
#include <stdlib.h>
#define STUB(name) void name(void) { fprintf(stderr, #name ": rendering not built\n"); abort(); }
STUB(mjr_addAux) STUB(mjr_blitAux) STUB(mjr_blitBuffer) STUB(mjr_changeFont)
STUB(mjr_defaultContext) STUB(mjr_drawPixels) STUB(mjr_figure) STUB(mjr_findRect)
STUB(mjr_finish) STUB(mjr_freeContext) STUB(mjr_getError) STUB(mjr_makeContext)
STUB(mjr_overlay) STUB(mjr_readPixels) STUB(mjr_render) STUB(mjr_restoreBuffer)
STUB(mjr_setAux) STUB(mjr_setBuffer) STUB(mjr_uploadHField) STUB(mjr_uploadMesh)
STUB(mjr_uploadTexture) STUB(mjui_add) STUB(mjui_addToSection) STUB(mjui_event)
STUB(mjui_render) STUB(mjui_resize) STUB(mjui_update)
C

"$VENV/bin/python" - "$PKG/builder.py" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
edits = [
    ("libraries=['mujoco210'],", "libraries=['mujoco210nogl'],"),
    ('''            join(self.CYMJ_DIR_PATH, "gl", "osmesashim.c"))
        self.extension.libraries.extend(['glewosmesa', 'OSMesa', 'GL'])''',
     '''            join(self.CYMJ_DIR_PATH, "gl", "dummyshim.c"))
        self.extension.sources.append(join(self.CYMJ_DIR_PATH, "gl", "mjr_stubs.c"))'''),
    ('''        fix_shared_library(so_file_path, 'libmujoco210.so', 'libmujoco210.so')
        fix_shared_library(so_file_path, 'libglewosmesa.so', 'libglewosmesa.so')''',
     '''        fix_shared_library(so_file_path, 'libmujoco210nogl.so', 'libmujoco210nogl.so')'''),
]
for old, new in edits:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open(p, "w").write(s)
PY

# Build now. MUJOCO_PY_FORCE_CPU selects the CPU builder patched above (otherwise
# an NVIDIA driver selects the GPU one). uv's CPython reports CC=cc, so distutils
# emits "-R<dir>" for the rpath, which gcc rejects: use -Wl,-rpath instead.
PATH="$VENV/bin:$PATH" LD_LIBRARY_PATH="$MUJOCO/bin:${LD_LIBRARY_PATH:-}" MUJOCO_PY_FORCE_CPU=1 \
  "$VENV/bin/python" -c '
import distutils.unixccompiler as u
u.UnixCCompiler.runtime_library_dir_option = lambda self, d: "-Wl,-rpath," + d
import mujoco_py
sim = mujoco_py.MjSim(mujoco_py.load_model_from_xml("<mujoco><worldbody><body><joint/><geom size=\".1\"/></body></worldbody></mujoco>"))
sim.step()
print("mujoco_py", mujoco_py.__version__, "built (physics only)")' 2>&1 | tail -1
echo "export D4RL_MUJOCO_PY_PYTHON=$VENV/bin/python  # (this is the default)"
