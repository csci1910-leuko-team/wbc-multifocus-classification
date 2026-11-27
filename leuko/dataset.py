import csv
import hashlib
from pathlib import Path, PurePosixPath
import re

from .config import ROOT

VALIDATION_SPLIT = ROOT / "data" / "validation_split.csv"
VALIDATION_SHA256 = "6b4050d4e93110acd838bd1a4cb6b3300ce806feb1c85b661d45a3e127830e5d"


def index_main_dataset(archive):
    members = {}
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if info.is_dir() or any(
            part.casefold() in {"validation", "__macosx"} for part in path.parts
        ):
            continue
        if path.name in {"labels.csv", "slide_number.csv"} or re.fullmatch(
            r"\d+_0\.jpg", path.name
        ):
            if path in members:
                raise ValueError(f"Duplicate main-dataset ZIP member: {path}")
            members[path] = info

    roots = [
        p.parent
        for p in members
        if p.name == "labels.csv" and p.parent / "slide_number.csv" in members
    ]
    if len(roots) != 1:
        raise ValueError(f"Expected one main directory with both metadata files, found {roots}")
    root = roots[0]
    images = {
        int(p.stem.split("_")[0]): info
        for p, info in members.items()
        if p.parent == root and re.fullmatch(r"\d+_0\.jpg", p.name)
    }
    print(f"Main ZIP directory: {root} | Focus-0 images: {len(images):,}")
    return images, members[root / "labels.csv"], members[root / "slide_number.csv"]


SPLIT_SHA256 = "d4bc6d64895d8678905e6d5d8b906cdd4faa5ce8ec1f82c6e0fa16cac57ca131"


def split_digests(path):
    # Git may check out the same CSV records with LF or CRLF line endings.
    lf = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return {hashlib.sha256(data).hexdigest() for data in (lf, lf.replace(b"\n", b"\r\n"))}


def verify_split(path):
    if SPLIT_SHA256 not in split_digests(path):
        raise ValueError("Split differs from the recorded Park experiment")


def load_validation_rows(rows, path=VALIDATION_SPLIT):
    """Map the frozen roles to row indices in a loaded Park split table."""
    import numpy as np

    if VALIDATION_SHA256 not in split_digests(path):
        raise ValueError("Validation roles differ from the archived CNN subdivision")
    with Path(path).open(newline="", encoding="utf8") as stream:
        roles = {
            int(row["img_num"]): (int(row["slide_num"]), row["role"])
            for row in csv.DictReader(stream)
        }
    indices = {"development": [], "audit": []}
    seen = set()
    for i, row in enumerate(rows):
        if row["split"] != "val":
            continue
        cell = int(row["img_num"])
        if cell in seen or cell not in roles or int(row["slide_num"]) != roles[cell][0]:
            raise ValueError("Cell or slide differs from the frozen validation split")
        seen.add(cell)
        indices[roles[cell][1]].append(i)
    if seen != roles.keys():
        raise ValueError("Incomplete validation population")
    return np.array(indices["development"]), np.array(indices["audit"])


def stack_members(focus_zero, cell_id, planes, entries):
    main = PurePosixPath(focus_zero.filename)
    members = [str(main.with_name(f"{cell_id}_{plane}.jpg")) for plane in range(planes)]
    missing = [member for member in members if member not in entries]
    if missing:
        raise FileNotFoundError(f"Missing main-folder focal images: {missing}")
    return members


def read_stack(archive, members, size):
    import io

    import numpy as np
    from PIL import Image

    images = []
    for member in members:
        with Image.open(io.BytesIO(archive.read(member))) as image:
            images.append(
                np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))
            )
    return np.concatenate(images, axis=2)


def prepare_cnn_data(
    config, dataset_zip, split_path, OUTPUT, cache_folder, validation_split=VALIDATION_SPLIT
):
    import io
    from zipfile import ZipFile

    import numpy as np

    SIZE = config["size"]
    PLANES = config["planes"]
    IN_CHANNELS = 3 * PLANES
    RUN_ID = OUTPUT.name

    def read_csv(stream):
        return list(csv.DictReader(stream))

    with split_path.open(encoding="utf-8-sig", newline="") as f:
        rows = read_csv(f)
    split_digest = hashlib.sha256(split_path.read_bytes()).hexdigest()
    ids = np.array([int(r["img_num"]) for r in rows])
    slides = np.array([int(r["slide_num"]) for r in rows])
    partitions = np.array([r["split"] for r in rows])
    labels = np.array([r["label"] for r in rows])
    assert len(ids) == len(set(ids)) == 25773
    assert set(partitions) == {"train", "val", "test"}
    slide_partitions = {}
    for slide, partition in zip(slides, partitions):
        assert slide_partitions.setdefault(slide, partition) == partition, "Slide leakage"

    # Keep the official split intact and make a fixed slide-grouped subdivision within validation
    train_rows = np.flatnonzero(partitions == "train")
    dev_rows, audit_rows = load_validation_rows(rows, validation_split)
    classes = np.unique(labels[train_rows])
    class_id = {c: i for i, c in enumerate(classes)}
    targets = np.array([class_id[label] for label in labels])
    class_id["blast"]

    runtime_zip = dataset_zip
    active_rows = np.flatnonzero(partitions != "test")
    cache_folder.mkdir(exist_ok=True)
    cache_path = cache_folder / f"{RUN_ID}_focus_stack.npy"
    pixels = np.lib.format.open_memmap(
        cache_path, mode="w+", dtype=np.uint8, shape=(len(active_rows), SIZE, SIZE, IN_CHANNELS)
    )
    with ZipFile(runtime_zip) as archive:
        paths, labels_member, slides_member = index_main_dataset(archive)

        def metadata(member, field):
            with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig") as f:
                return {int(r["img_num"]): r[field] for r in read_csv(f)}

        official_labels = metadata(labels_member, "label")
        official_slides = metadata(slides_member, "slide_num")
        for i, key in enumerate(ids):
            assert (
                key in paths
                and official_labels[key] == labels[i]
                and int(official_slides[key]) == slides[i]
            )
        # Resolve every focal image directly beside the main focus 0 image.
        entries = set(archive.namelist())
        stacks = []
        for i in active_rows:
            key = ids[i]
            stacks.append(stack_members(paths[key], key, PLANES, entries))
        for j, members in enumerate(stacks):
            pixels[j] = read_stack(archive, members, SIZE)
            if (j + 1) % 2000 == 0:
                print(f"Cached {j + 1:,}/{len(stacks):,} cells")
        pixels.flush()
    row_to_pixel = np.full(len(ids), -1)
    row_to_pixel[active_rows] = np.arange(len(active_rows))
    with (OUTPUT / "validation_roles.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["img_num", "slide_num", "role"])
        for role, group in [("development", dev_rows), ("audit", audit_rows)]:
            w.writerows((ids[i], slides[i], role) for i in group)
    print(
        {
            name: len(group)
            for name, group in [
                ("train", train_rows),
                ("development", dev_rows),
                ("audit", audit_rows),
            ]
        }
    )

    return (
        ids,
        slides,
        labels,
        targets,
        classes,
        train_rows,
        dev_rows,
        audit_rows,
        pixels,
        row_to_pixel,
        split_digest,
    )
