"""冒烟测试：阶段 1 验证骨架可导入、配置可加载。"""


def test_package_imports() -> None:
    """smartrum 包可正常导入。"""
    import smartrum

    assert smartrum.__version__


def test_settings_loads_defaults() -> None:
    """Settings 加载默认值，输出目录可建。"""
    from smartrum.config import get_settings

    s = get_settings()
    assert s.main_model
    assert s.samples_dir.name == "samples"
    s.ensure_dirs()
    assert s.output_dir.exists()


def test_regression_samples_present() -> None:
    """回归样本文件就位（黄金回归集）。"""
    from smartrum.config import get_settings

    s = get_settings()
    assert (s.samples_dir / "XRF光谱数据.xlsx").exists()
    assert (s.samples_dir / "XRF光谱图.png").exists()
