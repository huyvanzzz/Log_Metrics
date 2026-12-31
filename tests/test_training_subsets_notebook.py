import copy
import json
from collections import Counter
from pathlib import Path

import pytest

from scripts.training_subset_core import (
    MAP_TASKS, coverage_quota, proportional_quota, temporal_pick, select_map,
    select_drive, drive_index, media_plan, dump_json, verify_roundtrip,
    read_map_metadata, safe_relative,
    map_media_eligibility,
)


def map_record(i, category="city"):
    return {
        "frame_id": f"FR{i}", "images": [f"data/train/images/FR{i}/front.jpg"],
        "conversations": [
            {"question_type": task, "question": f"Question {task}",
             "options": [category], "answer": 0}
            for task in MAP_TASKS
        ] + [{"question_type": "CAP", "question": "Describe", "options": [], "answer": "Scene"}],
        "extra_original_field": {"keep": True},
    }


QUESTIONS = [
    "Describe the 3 most important objects in the current scene.",
    "What is the best way to avoid a collision? Choose from A or B.",
    "What is the future state of object <o1,CAM_FRONT,0.5,0.5>?",
]


def drive_record(scene, frame, question):
    return {
        "idx": f"{scene:032x}_{frame:032x}_{question + 1}",
        "image": [f"samples/CAM_FRONT/view__{frame * 1_000_000}.jpg"],
        "question": QUESTIONS[question], "answer": "Reasoning. Final Answer: safe.",
        "lidar": f"log__LIDAR_TOP__{frame * 1_000_000}.pcd.bin",
    }


@pytest.mark.parametrize("n", [0, 1, 2, 4, 11, 30])
def test_hamilton_exact_and_bounded(n):
    counts = {"a": 7, "b": 13, "c": 10}
    quota = proportional_quota(counts, n)
    assert sum(quota.values()) == n
    assert all(abs(quota[k] - n * v / 30) < 1 for k, v in counts.items())
    assert quota == proportional_quota(counts, n)


def test_scene_coverage_caps_and_small_budget():
    caps = {"short": 1, "medium": 2, "long": 20}
    quota = coverage_quota(caps, 10)
    assert quota["short"] == 1 and quota["medium"] == 2 and quota["long"] == 7
    assert sum(v > 0 for v in coverage_quota(caps, 2).values()) == 2
    assert coverage_quota(caps, 0) == dict.fromkeys(caps, 0)


def test_time_sampling_uses_time_not_lexicographic_or_row_order():
    times = {"f10": 0., "f2": 1., "f30": 100., "f1": 101.}
    selected = temporal_pick(list(reversed(times)), 3, times)
    assert len(set(selected)) == 3
    assert selected[0] == "f10" and selected[-1] == "f1"
    assert temporal_pick(list(times), 0, times) == []


def test_map_preserves_shape_types_and_complete_tasks():
    records = [map_record(i, "city" if i < 5 else "rural") for i in range(8)]
    original = copy.deepcopy(records)
    subset, selected, index, audit = select_map(records, 5)
    assert records == original
    assert len(subset) == 5
    assert len({x["scene"] for x in selected}) == 2
    for record, metadata in zip(subset, selected):
        source = original[metadata["source_index"]]
        assert record.keys() == source.keys()
        assert all(isinstance(c["answer"], int) for c in record["conversations"])
        assert Counter(c["question_type"] for c in record["conversations"]) == Counter(MAP_TASKS)
        assert record["extra_original_field"] == source["extra_original_field"]


def test_map_proxy_uses_answer_text_not_choice_index():
    records = [map_record(1), map_record(2)]
    records[1]["conversations"][0]["options"] = ["rural", "city"]
    records[1]["conversations"][0]["answer"] = 1
    _, _, index, _ = select_map(records, 2)
    assert len({x["scene"] for x in index}) == 1


def test_map_true_metadata_is_complete_and_overrides_fr_order(tmp_path):
    records = [map_record(i) for i in range(4)]
    path = tmp_path / "mapping.csv"
    path.write_text("frame_id,scene_id,time_value\nFR0,s,99\nFR1,s,0\nFR2,s,50\nFR3,s,10\n")
    metadata = read_map_metadata(path)
    _, selected, _, _ = select_map(records, 2, metadata=metadata, require_metadata=True)
    assert {x["frame"] for x in selected} == {"FR0", "FR1"}
    with pytest.raises(ValueError, match="requires"):
        select_map(records, 2, require_metadata=True)
    metadata.pop("FR3")
    with pytest.raises(ValueError, match="Missing MAP metadata"):
        select_map(records, 2, metadata=metadata)


def test_map_incomplete_frame_and_duplicate_frame_id():
    records = [map_record(i) for i in range(3)]
    records[0]["conversations"].pop(0)
    _, _, _, audit = select_map(records, 2)
    assert audit["incomplete_frames"] == ["FR0"]
    with pytest.raises(ValueError, match="Duplicate MAP"):
        select_map([records[1], records[1]], 1)


def test_drive_quotas_scene_coverage_unchanged_values_and_reproducibility():
    records = [drive_record(s, s * 20 + f, q) for s in range(1, 4)
               for f in range(1, 6) for q in range(3)]
    before = copy.deepcopy(records)
    a, meta, _, audit = select_drive(records, 27)
    b, other, _, _ = select_drive(records, 27)
    assert a == b and meta == other and records == before
    assert len(a) == 27 and Counter(x["stratum"] for x in meta) == audit["stratum_quota"]
    for task in audit["stratum_quota"]:
        assert len({x["scene"] for x in meta if x["stratum"] == task}) == 3
    assert len({x["frame"] for x in meta}) == 15  # favor new frames across tasks
    assert all(record == records[x["source_index"]] for record, x in zip(a, meta))


def test_drive_task_mode_and_zero_quota():
    records = [drive_record(1, f, q) for f in range(1, 5) for q in range(3)]
    subset, meta, _, audit = select_drive(records, 1, stratify="task")
    assert len(subset) == 1 and sum(audit["stratum_quota"].values()) == 1
    assert len({x["task"] for x in meta}) == 1


def test_drive_dedup_does_not_distort_raw_distribution_silently():
    record = drive_record(1, 1, 0)
    duplicate = dict(record, idx=record["idx"].rsplit("_", 1)[0] + "_99")
    with pytest.raises(ValueError, match="unique QA capacity"):
        select_drive([record, duplicate], 2)
    result, _, _, audit = select_drive([record, duplicate], 1)
    assert len(result) == 1 and audit["exact_duplicate_source_indices"] == [1]


def test_drive_unknown_task_and_inconsistent_frame_fail():
    record = drive_record(1, 1, 0)
    with pytest.raises(ValueError, match="Unmapped"):
        drive_index([dict(record, question="Unseen question")])
    second = drive_record(1, 1, 1)
    second["image"] = ["different.jpg"]
    with pytest.raises(ValueError, match="Inconsistent"):
        drive_index([record, second])


def test_media_missing_is_not_silently_dropped_and_paths_stay_original(tmp_path):
    record = map_record(1)
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    with pytest.raises(FileNotFoundError, match="Missing"):
        media_plan([record], "maplm", [source], target, True)
    assert not list(target.rglob("*.jpg"))
    relative = Path(record["images"][0])
    original = source / relative
    original.parent.mkdir(parents=True)
    original.write_bytes(b"fake-image-fixture")
    report = media_plan([record], "maplm", [source], target, True)
    assert (target / relative).read_bytes() == original.read_bytes()
    assert report["missing_files"] == []
    for raw in ["../../secrets", "/absolute/image.jpg", "C:/absolute/image.jpg"]:
        with pytest.raises(ValueError):
            safe_relative(raw)


def test_map_missing_media_excludes_whole_frame_keeps_original_indices_and_quota(tmp_path):
    records = [map_record(i) for i in range(20)]
    for record in records:
        frame = record['frame_id']
        record['images'] = [f'data/train/images/{frame}/{name}.jpg'
                            for name in ('front', 'left', 'right', 'bev')]
    # Frame 0 has 3/4 images; frames 1..4 have none. Others are complete.
    for i, record in enumerate(records):
        for j, raw in enumerate(record['images']):
            if (i == 0 and j < 3) or i >= 5:
                image = tmp_path / raw
                image.parent.mkdir(parents=True, exist_ok=True)
                image.write_bytes(b'image')
    eligible, audit = map_media_eligibility(records, [tmp_path])
    assert len(eligible) == 15 and 'FR0' not in eligible
    assert audit['frames_with_missing_images'] == 5
    assert audit['missing_images'] == 17
    assert audit['found_images'] == 63
    # 10% of the ORIGINAL 20 frames is 2, not 10% of the remaining 15.
    target = len(records) // 10
    subset, metadata, pool, selection_audit = select_map(records, target, eligible_frames=eligible)
    assert len(subset) == 2 and len(pool) == 15
    assert set(selection_audit['excluded_media_frame_ids']) == {f'FR{i}' for i in range(5)}
    assert all(x['source_index'] >= 5 for x in metadata)
    assert all(result['images'] == records[x['source_index']]['images']
               for result, x in zip(subset, metadata))
    copied = tmp_path / 'export'
    copied.mkdir()
    result = media_plan(subset, 'maplm', [tmp_path], copied, True)
    assert result['missing_files'] == [] and result['referenced_files'] == 8
    with pytest.raises(ValueError, match='not automatically reduced'):
        select_map(records, 16, eligible_frames=eligible)


def test_map_media_scan_requires_at_least_one_complete_frame_and_searches_all_roots(tmp_path):
    records = [map_record(1)]
    with pytest.raises(FileNotFoundError, match='No MAP frame'):
        map_media_eligibility(records, [tmp_path / 'wrong-root'])
    root = tmp_path / 'attached-images'
    path = root / records[0]['images'][0]
    path.parent.mkdir(parents=True)
    path.write_bytes(b'image')
    eligible, audit = map_media_eligibility(records, [tmp_path / 'wrong-root', root])
    assert eligible == {'FR1'} and audit['missing_images'] == 0


def test_json_roundtrip_and_standalone_notebook(tmp_path):
    path = tmp_path / "train.json"
    records = [map_record(1)]
    dump_json(path, records)
    assert verify_roundtrip(path, records)["roundtrip_equal"]
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/kaggle_maplm_drivelmmo1_training_subsets.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    for cell in code:
        compile(cell, "<notebook>", "exec")
    assert all("from scripts" not in cell for cell in code)
    assert "RUN_UPLOAD = False" in code[0]
    assert "TRAIN_FRACTION = 0.10" in code[0]
    assert "dataset_create_new" in code[-1] and "convert_to_csv=False" in code[-1]
