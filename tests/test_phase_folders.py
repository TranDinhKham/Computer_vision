import pytest

from tools.make_phase_folders import PHASES, ROOT, build, remove_tree


@pytest.fixture
def phases(tmp_path, monkeypatch):
    # Bỏ kết quả chạy sẵn (video nặng), chỉ kiểm tra code và hướng dẫn.
    monkeypatch.setattr("tools.make_phase_folders.PHASES", {k: {**v, "results": []} for k, v in PHASES.items()})
    folder = tmp_path / "phases"
    build(folder)
    yield folder
    remove_tree(folder)  # File chỉ đọc nên pytest không tự dọn được


def test_every_code_file_belongs_to_a_phase():
    listed = {file for phase in PHASES.values() for file, _ in phase["files"]}
    code = {p.relative_to(ROOT).as_posix() for folder in ("src", "labs", "tools", "evaluation", "tests")
            for p in (ROOT / folder).glob("*.py") if p.stat().st_size}
    assert code - listed == {"tools/make_phase_folders.py", "tests/test_phase_folders.py"}


def test_copies_match_and_can_be_rebuilt(phases):
    assert len(list(phases.iterdir())) == 10
    build(phases)  # Chạy lần hai phải thay được các file chỉ đọc
    for name, phase in PHASES.items():
        assert (phases / name / "HUONG_DAN.md").is_file() and (phases / name / "spec.md").is_file()
        for file, _ in phase["files"]:
            assert (phases / name / file).read_bytes() == (ROOT / file).read_bytes()
