# PyInstaller 打包配置：单文件 exe
# 本地打：pip install pyinstaller && pyinstaller mnemo.spec
import os
ROOT = os.path.abspath('.')
datas = [
    (os.path.join(ROOT, 'config'), 'config'),
]
_npz = os.path.join(ROOT, 'models', 'mnemo_sonnet_evo1.npz')
if os.path.exists(_npz):
    datas.append((_npz, 'models'))
a = Analysis(
    [os.path.join(ROOT, 'scripts', 'run_demo.py')],
    pathex=[ROOT], binaries=[], datas=datas,
    hiddenimports=['numpy'], hookspath=[], runtime_hooks=[],
    excludes=['tkinter', 'matplotlib', 'torch'],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [],
          name='mnemo-sonnet', debug=False, strip=False,
          upx=True, console=True)
