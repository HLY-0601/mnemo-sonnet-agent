# PyInstaller 打包配置：单文件 exe（v2，入口改 mnemo_entry.py）
# 本地打：pip install pyinstaller numpy && pyinstaller mnemo.spec
# mnemo_entry.py / mnemo.spec 放仓根目录，workflow 放 .github/workflows/
import os
ROOT = os.path.abspath('.')
datas = [
    (os.path.join(ROOT, 'config'), 'config'),
]
_npz = os.path.join(ROOT, 'models', 'mnemo_sonnet_evo1.npz')
if os.path.exists(_npz):
    datas.append((_npz, 'models'))
a = Analysis(
    [os.path.join(ROOT, 'mnemo_entry.py')],
    pathex=[ROOT, os.path.join(ROOT, 'scripts')],
    binaries=[], datas=datas,
    hiddenimports=['numpy', 'run_demo'],
    hookspath=[], runtime_hooks=[],
    excludes=['tkinter', 'matplotlib', 'torch'],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [],
          name='mnemo-sonnet', debug=False, strip=False,
          upx=True, console=True)
