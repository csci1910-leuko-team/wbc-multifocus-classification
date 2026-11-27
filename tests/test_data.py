from collections import Counter
import csv
import io
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
from sklearn.model_selection import GroupShuffleSplit

from leuko.config import MODELS, ROOT
from leuko.dataset import (
    index_main_dataset,
    load_validation_rows,
    read_stack,
    stack_members,
    verify_split,
)
from leuko.features import features
from leuko.pipeline import main


def test_fixed_split():
    path = ROOT / "data/data_split.csv"
    verify_split(path)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["img_num"] for r in rows}) == len(rows) == 25773
    assert Counter(r["split"] for r in rows) == {"train": 18041, "val": 4075, "test": 3657}
    slides = {}
    for r in rows:
        assert slides.setdefault(r["slide_num"], r["split"]) == r["split"]
    groups = np.array([int(r["slide_num"]) for r in rows if r["split"] == "val"])
    dev, audit = next(
        GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=2026).split(
            groups, groups=groups
        )
    )
    assert (len(dev), len(audit)) == (2178, 1897)
    assert set(groups[dev]).isdisjoint(groups[audit])

    frozen = load_validation_rows(rows)
    val = np.array([i for i, r in enumerate(rows) if r["split"] == "val"])
    for actual, historical in zip(frozen, (val[dev], val[audit]), strict=True):
        np.testing.assert_array_equal(actual, historical)
        assert len({rows[i]["slide_num"] for i in actual}) == 20


def test_cnn_preflight_rejects_changed_roles(tmp_path):
    path = tmp_path / "roles.csv"
    path.write_bytes(
        (ROOT / "data/validation_split.csv").read_bytes().replace(b"audit", b"development", 1)
    )
    with pytest.raises(ValueError, match="Validation roles differ"):
        main(["--model", "small_cnn_v1", "--check", "--validation-split", str(path)])


@pytest.mark.parametrize("model", MODELS)
def test_pipeline_preflight(model):
    main(["--model", model, "--check"])


def test_archive_and_features(tmp_path):
    path = tmp_path / "fixture.zip"
    with ZipFile(path, "w") as z:
        for name in ["labels.csv", "slide_number.csv"]:
            z.writestr("park/" + name, "metadata")
            z.writestr("park/validation/" + name, "ignored")
        for plane in range(10):
            buf = io.BytesIO()
            Image.new("RGB", (200, 200), (plane * 20,) * 3).save(buf, format="JPEG")
            z.writestr(f"park/7_{plane}.jpg", buf.getvalue())
        z.writestr("park/validation/7_0.jpg", b"ignore")
    with ZipFile(path) as z:
        images, *_ = index_main_dataset(z)
        assert list(images) == [7]
        members = stack_members(images[7], 7, 10, set(z.namelist()))
        x = read_stack(z, members, 96)
        assert x.shape == (96, 96, 30)
        assert np.array_equal(x[0, 0, ::3], np.arange(10) * 20)
        assert read_stack(z, members[:1], 128).shape == (128, 128, 3)
        assert len(features(z.read(members[0]))) == 32
        with pytest.raises(FileNotFoundError):
            stack_members(images[7], 7, 10, set(members[:-1]))


def test_split_checkout_line_endings(tmp_path):
    source = (ROOT / "data/data_split.csv").read_bytes().replace(b"\r\n", b"\n")
    path = tmp_path / "split.csv"
    for contents in (source, source.replace(b"\n", b"\r\n")):
        path.write_bytes(contents)
        verify_split(path)
    path.write_bytes(source.replace(b"train", b"audit", 1))
    with pytest.raises(ValueError):
        verify_split(path)
