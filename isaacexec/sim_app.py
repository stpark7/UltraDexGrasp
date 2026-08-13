"""SimulationApp 싱글턴 런처.

규칙: omni.*/isaacsim.*/pxr을 import하는 모든 모듈은 그 import 이전에
launch_app()이 호출돼 있어야 한다 (torch/warp/curobo/bodex는 무관).
"""
import atexit
import ctypes
import os
import sys

_app = None


def launch_app(headless=True):
    global _app
    if _app is not None:
        return _app
    # 이 머신의 시스템 libstdc++에는 CXXABI_1.3.15가 없어 kit 프로세스 안에서 scipy C확장이
    # 로드되지 않는다 → conda env의 최신 libstdc++를 kit보다 먼저 전역 로드 (M0에서 실측).
    libstdcpp = os.path.join(sys.prefix, 'lib', 'libstdc++.so.6')
    if os.path.exists(libstdcpp):
        ctypes.CDLL(libstdcpp, mode=ctypes.RTLD_GLOBAL)
    os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
    from isaacsim import SimulationApp
    # kit은 sys.argv의 -h/--help를 가로채 자체 usage를 찍고 종료시킨다
    # → 앱 생성 동안만 가려서 click 등 실제 CLI 파서에 도달하게 한다
    shielded = [a for a in sys.argv[1:] if a in ('-h', '--help')]
    if shielded:
        sys.argv = [a for a in sys.argv if a not in ('-h', '--help')]
    try:
        _app = SimulationApp({'headless': headless})
    finally:
        # 생성자가 예외를 던져도 sys.argv를 반드시 원상 복구한다. 끝에 다시 붙이므로
        # 원래 위치가 아니라 맨 뒤로 이동하지만(순서 변경은 의도된 것), click을 비롯한
        # 대부분의 CLI 파서는 옵션 순서와 무관하게 동작하므로 문제 없다.
        if shielded:
            sys.argv.extend(shielded)
    atexit.register(close_app)
    return _app


def close_app():
    global _app
    if _app is not None:
        _app.close()
        _app = None
