"""
kernel.py — 只读内核的加载与随机数隔离
=======================================

内核 ``nulling_main_indep.py`` 在 :714 与 :865 硬编码了 ``np.random.seed(101)``
与 ``np.random.seed(42)``。外层做 Monte-Carlo 时,这两行会把全局随机流重置,
使不同 MC 实现之间产生隐蔽的相关性(缺陷 B.3)。

内核只读,无法删除这两行。本模块提供 ``isolated_seed()`` 上下文管理器:
进入时把 ``np.random.seed`` 临时替换为无操作函数并按调用方给定的种子播种,
退出时**无条件**恢复。相比原 ``tolerance_core.py:194-226`` 的手写补丁,
这里的实现:

  * 用 ``contextlib.contextmanager`` 保证异常路径也能恢复;
  * 用 ``threading.RLock`` 串行化,避免多线程下互相踩踏;
  * 记录嵌套深度,支持安全嵌套调用。

注意:该补丁修改 ``numpy.random`` 模块的全局属性,因此**不能**在多线程中并发
使用不同种子。多进程(``multiprocessing``)是安全的,因为各进程有独立的模块副本。
需要真正的并行 MC 时,应在进程级并行,而非线程级。
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import numpy as np


class KernelError(RuntimeError):
    """内核未加载或路径无效。"""


_KERNEL: ModuleType | None = None
_SEED_LOCK = threading.RLock()
_SEED_DEPTH = 0
_ORIGINAL_SEED = np.random.seed


# ---------------------------------------------------------------------------
# 内核加载
# ---------------------------------------------------------------------------

def load_kernel(src_path: str | Path | None = None, force: bool = False) -> ModuleType:
    """导入只读物理内核 ``nulling_main_indep.py``。

    Parameters
    ----------
    src_path
        内核绝对路径。为空时依次尝试环境变量 ``NULLING_SRC`` 与仓库内默认位置
        ``<repo>/code_main/nulling_main_indep/nulling_main_indep.py``。
    force
        即使同一路径已加载也强制重新执行。默认 False。

    幂等性（重要）
    --------------
    同一路径重复调用返回**同一个模块对象**。早期实现每次都重新 exec，
    会产生多份彼此独立的内核副本；由于模块级函数（如 :192 的 ``rotate_points``）
    按各自副本的全局名字解析，对其中一份打补丁不会影响另一份，
    从而导致依赖猴子补丁的测试**静默失效**（表现为"破坏后仍然正确"）。
    ``tests/test_reconstruction.py::test_sign_convention_is_load_bearing``
    即为此行为的回归。
    """
    global _KERNEL

    if src_path is None:
        src_path = os.environ.get("NULLING_SRC") or _default_kernel_path()
    src_path = Path(src_path).resolve()

    if (not force and _KERNEL is not None
            and getattr(_KERNEL, "__nulling_ext_src__", None) == str(src_path)):
        return _KERNEL

    if not src_path.is_file():
        raise KernelError(
            f"找不到物理内核文件: {src_path}\n"
            "请传入 src_path,或设置环境变量 NULLING_SRC 指向 nulling_main_indep.py。"
        )

    spec = importlib.util.spec_from_file_location("nulling_kernel", src_path)
    if spec is None or spec.loader is None:
        raise KernelError(f"无法为 {src_path} 创建模块规格。")
    module = importlib.util.module_from_spec(spec)
    sys.modules["nulling_kernel"] = module

    # 内核目录为只读约定的一部分: 禁止 import 在其中生成 __pycache__/*.pyc,
    # 以保证该目录除源文件外不出现任何新增内容。
    _prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = _prev_dont_write

    _assert_kernel_contract(module, src_path)
    module.__nulling_ext_src__ = str(src_path)
    _KERNEL = module
    return module


def _default_kernel_path() -> Path:
    """<repo>/code_main/other_code/nulling_ext/kernel.py -> 内核默认位置。"""
    return (
        Path(__file__).resolve().parents[2]
        / "nulling_main_indep"
        / "nulling_main_indep.py"
    )


def _assert_kernel_contract(module: ModuleType, src_path: Path) -> None:
    """校验内核提供了扩展层依赖的符号,避免下游出现晦涩的 AttributeError。"""
    required = [
        "DataHub",
        "TargetSimulationModule",
        "SamplingConfigModule",
        "DetectionSimulationModule",
        "DataProcessingModule",
        "get_perturbed_transmission",
        "black_body",
        "ensure_output_dirs",
    ]
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise KernelError(
            f"内核 {src_path} 缺少扩展层所需的符号: {missing}\n"
            "内核接口可能已变更,请同步更新 nulling_ext。"
        )


def get_kernel() -> ModuleType:
    """返回已加载的内核;未加载时尝试按默认路径自动加载。"""
    if _KERNEL is None:
        return load_kernel()
    return _KERNEL


# ---------------------------------------------------------------------------
# 随机数隔离 (缺陷 B.3)
# ---------------------------------------------------------------------------

def _noop_seed(*_args, **_kwargs) -> None:
    """吞掉内核内部的 np.random.seed 调用。"""


@contextmanager
def isolated_seed(seed: int | None = None):
    """屏蔽内核内部硬编码的 ``np.random.seed``,由调用方掌控随机流。

    用法::

        with isolated_seed(seed=17):
            hub.update(kernel.DetectionSimulationModule().run(hub))

    内核 :714 / :865 的 ``np.random.seed(101/42)`` 在块内变为无操作,
    因此每次调用得到**真正独立**的 piston 实现。
    """
    global _SEED_DEPTH

    with _SEED_LOCK:
        if _SEED_DEPTH == 0:
            if seed is not None:
                _ORIGINAL_SEED(seed)
            np.random.seed = _noop_seed  # type: ignore[assignment]
        elif seed is not None:
            # 嵌套调用: 补丁已生效,直接用原函数播种
            _ORIGINAL_SEED(seed)
        _SEED_DEPTH += 1

    try:
        yield
    finally:
        with _SEED_LOCK:
            _SEED_DEPTH -= 1
            if _SEED_DEPTH == 0:
                np.random.seed = _ORIGINAL_SEED  # type: ignore[assignment]
