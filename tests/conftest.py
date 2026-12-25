import pytest


def pytest_addoption(parser):
    parser.addoption("--models", default="yolov8n,yolov8s", help="comma-separated model names")
    parser.addoption("--device", default="cpu", help="cpu, cuda, cuda:0, ...")
    parser.addoption("--imgsz", type=int, default=320, help="input size (multiple of 32)")
    parser.addoption("--run-slow", action="store_true", help="also run val/train/export tests")


def pytest_generate_tests(metafunc):
    if "model_name" in metafunc.fixturenames:
        names = metafunc.config.getoption("--models").split(",")
        metafunc.parametrize("model_name", names, scope="session")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip = pytest.mark.skip(reason="slow: use --run-slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def device(pytestconfig):
    return pytestconfig.getoption("--device")


@pytest.fixture(scope="session")
def imgsz(pytestconfig):
    return pytestconfig.getoption("--imgsz")
