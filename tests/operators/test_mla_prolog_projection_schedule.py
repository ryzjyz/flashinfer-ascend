"""Deterministic host-only tests for the generalized MLA projection planner."""
import ctypes
import math
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import pytest


CORES = (14, 20, 21, 24, 28, 30, 32)
HISTORICAL_T = (36, 97, 114, 128, 129, 144, 160, 191, 192, 257, 384, 512)
REJECT_DEVICE = 1 << 0
REJECT_E1 = 1 << 1
REJECT_WORKSPACE = 1 << 2
REJECT_ACCURACY = 1 << 3


class ProjectionSchedule(ctypes.Structure):
    _fields_ = [
        ("projectionSplits", ctypes.c_uint32),
        ("narrowM", ctypes.c_uint32),
        ("mTile", ctypes.c_uint32),
        ("mTiles", ctypes.c_uint32),
        ("workItems", ctypes.c_uint32),
        ("waves", ctypes.c_uint32),
        ("tail", ctypes.c_uint32),
        ("maxLaneItems", ctypes.c_uint32),
        ("maxLaneWork", ctypes.c_uint32),
        ("partialWriteBytes", ctypes.c_uint64),
        ("partialReadBytes", ctypes.c_uint64),
        ("extraPartialBytes", ctypes.c_uint64),
        ("mergeAddCount", ctypes.c_uint64),
        ("extraTileCount", ctypes.c_uint64),
        ("utilization", ctypes.c_double),
        ("worstSingleItemTail", ctypes.c_uint32),
        ("selection", ctypes.c_uint32),
    ]


class ProjectionScheduleCandidate(ctypes.Structure):
    _fields_ = [
        ("schedule", ProjectionSchedule),
        ("original", ctypes.c_uint32),
        ("deviceLegal", ctypes.c_uint32),
        ("e1Preserving", ctypes.c_uint32),
        ("workspaceValid", ctypes.c_uint32),
        ("accuracyValidated", ctypes.c_uint32),
        ("eligible", ctypes.c_uint32),
        ("selected", ctypes.c_uint32),
        ("rejectionReasons", ctypes.c_uint32),
    ]


class ProjectionScheduleCacheStats(ctypes.Structure):
    _fields_ = [("hits", ctypes.c_uint64), ("misses", ctypes.c_uint64)]


SCHEDULE_FIELDS = [name for name, _ in ProjectionSchedule._fields_]
CANDIDATE_FIELDS = [name for name, _ in ProjectionScheduleCandidate._fields_ if name != "schedule"]
CANDIDATES = ((128, 1), (128, 2), (128, 3), (64, 1), (64, 2), (64, 3))


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def original_shape(t):
    if t <= 128:
        return 128, 3, 0
    if t <= 192:
        return 64, 1, 1
    if t <= 128:
        return 128, 2, 0
    return 128, 1, 0


def measured_override(t, cores, m_tile, split, narrow_m):
    if cores != 20 or m_tile != 128 or narrow_m != 0:
        return False
    if t <= 128:
        return split == 2
    if t <= 192:
        return split == 1
    return False


def split_work(split, part):
    if split == 1:
        return 20
    if split == 2:
        return 10
    return (7, 7, 6)[part]


def model_candidate(t, cores, m_tile, split, narrow_m):
    original = original_shape(t)
    m_tiles = ceil_div(t, m_tile)
    work_items = m_tiles * 7 * split
    waves = ceil_div(work_items, cores)
    lane_work = []
    for lane in range(cores):
        lane_work.append(sum(split_work(split, item % split)
                             for item in range(lane, work_items, cores)))
    original_flag = (m_tile, split, narrow_m) == original
    measured = measured_override(t, cores, m_tile, split, narrow_m)
    device_legal = m_tile == 128 or (m_tile == 64 and split == 1)
    e1_preserving = t <= 384 or (m_tile == 128 and split == 1 and narrow_m == 0)
    workspace_valid = split <= 3
    accuracy = original_flag or measured
    schedule = {
        "projectionSplits": split,
        "narrowM": narrow_m,
        "mTile": m_tile,
        "mTiles": m_tiles,
        "workItems": work_items,
        "waves": waves,
        "tail": work_items - cores * (waves - 1),
        "maxLaneItems": ceil_div(work_items, cores),
        "maxLaneWork": max(lane_work),
        "partialWriteBytes": t * split * 1792 * 4,
        "partialReadBytes": t * split * 1792 * 4,
        "extraPartialBytes": 2 * (split - 1) * t * 1792 * 4,
        "mergeAddCount": (split - 1) * t * 1792,
        "extraTileCount": (m_tiles - ceil_div(t, 128)) * 7 * split,
        "utilization": Fraction(work_items, cores * waves),
        "worstSingleItemTail": int(work_items > cores and work_items % cores == 1),
        "selection": 0 if original_flag else (
            (1 if t <= 128 else 2) if measured else 4),
    }
    return {
        "schedule": schedule,
        "original": int(original_flag),
        "deviceLegal": int(device_legal),
        "e1Preserving": int(e1_preserving),
        "workspaceValid": int(workspace_valid),
        "accuracyValidated": int(accuracy),
        "eligible": int(device_legal and e1_preserving and workspace_valid),
        "selected": 0,
        "rejectionReasons": (
            (0 if device_legal else REJECT_DEVICE)
            | (0 if e1_preserving else REJECT_E1)
            | (0 if workspace_valid else REJECT_WORKSPACE)
            | (0 if accuracy else REJECT_ACCURACY)
        ),
    }


def better(a, b):
    if a["waves"] != b["waves"]:
        return a["waves"] < b["waves"]
    if a["maxLaneWork"] != b["maxLaneWork"]:
        return a["maxLaneWork"] < b["maxLaneWork"]
    if a["utilization"] != b["utilization"]:
        return a["utilization"] > b["utilization"]
    if a["extraPartialBytes"] != b["extraPartialBytes"]:
        return a["extraPartialBytes"] < b["extraPartialBytes"]
    if a["extraTileCount"] != b["extraTileCount"]:
        return a["extraTileCount"] < b["extraTileCount"]
    if a["projectionSplits"] != b["projectionSplits"]:
        return a["projectionSplits"] < b["projectionSplits"]
    return a["mTile"] > b["mTile"]


def best_index(candidates, require_accuracy):
    eligible = [i for i, c in enumerate(candidates)
                if c["eligible"] and (c["accuracyValidated"] or not require_accuracy)]
    assert eligible
    best = eligible[0]
    for i in eligible[1:]:
        if better(candidates[i]["schedule"], candidates[best]["schedule"]):
            best = i
    return best


def actual_candidate(c, index):
    result = {name: getattr(c, name) for name in CANDIDATE_FIELDS}
    result["schedule"] = {name: getattr(c.schedule, name) for name in SCHEDULE_FIELDS}
    return result


def expected_field(name, value):
    return float(value) if name == "utilization" else value


def assert_candidate(actual, expected, context):
    for name in SCHEDULE_FIELDS:
        assert actual["schedule"][name] == expected_field(name, expected["schedule"][name]), (
            context, name, actual["schedule"][name], expected["schedule"][name])
    for name in CANDIDATE_FIELDS:
        assert actual[name] == expected[name], (context, name, actual[name], expected[name])


def assert_schedule(actual, expected, context):
    for name in SCHEDULE_FIELDS:
        assert getattr(actual, name) == expected_field(name, expected[name]), (
            context, name, getattr(actual, name), expected[name])


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    root = Path(__file__).resolve().parents[2]
    source = root / "tests/operators/native/mla_prolog_projection_schedule_test.cpp"
    include = root / "csrc/kernels/attention/mla_prolog/op_host"
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.fail("a C++ compiler is required for the native planner test; skipping is not allowed")
    output = tmp_path_factory.mktemp("planner_native") / "libplanner_test.so"
    command = [
        compiler, "-std=c++17", "-O2", "-shared", "-fPIC", "-pthread",
        "-DMLA_PROLOG_SCHEDULE_TESTING=1", f"-I{include}", str(source), "-o", str(output),
    ]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0:
        pytest.fail(f"native planner build failed ({result.returncode}):\n{result.stdout}")
    lib = ctypes.CDLL(str(output))
    candidate_array = ProjectionScheduleCandidate * 6
    lib.MlaScheduleEvaluate.argtypes = [ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(candidate_array), ctypes.c_uint32]
    lib.MlaScheduleEvaluate.restype = ctypes.c_int
    lib.MlaSchedulePlan.argtypes = [ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ProjectionSchedule)]
    lib.MlaSchedulePlan.restype = ctypes.c_int
    lib.MlaScheduleCached.argtypes = lib.MlaSchedulePlan.argtypes
    lib.MlaScheduleCached.restype = ctypes.c_int
    lib.MlaScheduleCacheStats.argtypes = []
    lib.MlaScheduleCacheStats.restype = ProjectionScheduleCacheStats
    lib.MlaScheduleCacheIndex.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.MlaScheduleCacheIndex.restype = ctypes.c_uint32
    lib.MlaScheduleBetter.argtypes = [ctypes.POINTER(ProjectionSchedule),
        ctypes.POINTER(ProjectionSchedule)]
    lib.MlaScheduleBetter.restype = ctypes.c_int
    lib.MlaScheduleResetCache.argtypes = []
    lib.MlaScheduleResetCache.restype = None
    return lib, candidate_array


def evaluate(lib, candidate_array, t, cores):
    native = candidate_array()
    count = lib.MlaScheduleEvaluate(t, cores, native, 6)
    assert count == 6, (t, cores, count)
    return native


def test_full_candidate_and_production_matrix(native):
    lib, candidate_array = native
    checked_rows = 0
    for cores in CORES:
        for t in range(1, 4097):
            expected = [model_candidate(t, cores, m, split, 1 if m == 64 else 0)
                        for m, split in CANDIDATES]
            production = best_index(expected, require_accuracy=True)
            raw = best_index(expected, require_accuracy=False)
            expected[production]["selected"] = 1
            native_rows = evaluate(lib, candidate_array, t, cores)
            for i, expected_row in enumerate(expected):
                assert_candidate(actual_candidate(native_rows[i], i), expected_row,
                                 ("candidate", t, cores, i))
                checked_rows += 1
            native_raw = best_index([
                actual_candidate(native_rows[i], i) for i in range(6)], require_accuracy=False)
            assert native_raw == raw, ("raw winner", t, cores, native_raw, raw)
            planned = ProjectionSchedule()
            assert lib.MlaSchedulePlan(t, cores, ctypes.byref(planned)) == 1
            assert_schedule(planned, expected[production]["schedule"],
                            ("production", t, cores, production))
    assert checked_rows == 172032


def test_known_lane_and_legacy_anchors(native):
    lib, candidate_array = native
    rows = evaluate(lib, candidate_array, 128, 20)
    small = actual_candidate(rows[2], 2)["schedule"]
    assert (small["workItems"], small["waves"], small["tail"], small["maxLaneItems"],
            small["maxLaneWork"], small["worstSingleItemTail"]) == (21, 2, 1, 2, 13, 1)
    for t in range(1, 4097):
        expected = model_candidate(t, 20, 128, 3, 0) if t <= 128 else None
        for cores in CORES:
            planned = ProjectionSchedule()
            assert lib.MlaSchedulePlan(t, cores, ctypes.byref(planned)) == 1
            if cores == 20 and t <= 128:
                m, split, narrow = 128, 2, 0
            elif cores == 20 and t <= 192:
                m, split, narrow = 128, 1, 0
            else:
                m, split, narrow = original_shape(t)
            assert (planned.mTile, planned.projectionSplits, planned.narrowM) == (m, split, narrow), (
                "anchor", t, cores, planned.mTile, planned.projectionSplits, planned.narrowM)
            if t > 384:
                assert (planned.mTile, planned.projectionSplits, planned.narrowM) == (128, 1, 0)


def test_comparator_tie_breaks(native):
    lib, _ = native
    base = ProjectionSchedule()
    base.projectionSplits = 2
    base.mTile = 128
    base.waves = 2
    base.maxLaneWork = 10
    base.utilization = 0.75
    base.extraPartialBytes = 100
    base.extraTileCount = 20

    def wins(**changes):
        other = ProjectionSchedule()
        ctypes.memmove(ctypes.byref(other), ctypes.byref(base), ctypes.sizeof(base))
        for key, value in changes.items():
            setattr(other, key, value)
        return bool(lib.MlaScheduleBetter(ctypes.byref(base), ctypes.byref(other)))

    assert wins(waves=3)
    assert wins(maxLaneWork=11)
    assert wins(utilization=0.5)
    assert wins(extraPartialBytes=101)
    assert wins(extraTileCount=21)
    assert wins(projectionSplits=3)
    assert wins(mTile=64)
    equal = ProjectionSchedule()
    ctypes.memmove(ctypes.byref(equal), ctypes.byref(base), ctypes.sizeof(base))
    assert not lib.MlaScheduleBetter(ctypes.byref(base), ctypes.byref(equal))
    dominant = ProjectionSchedule()
    ctypes.memmove(ctypes.byref(dominant), ctypes.byref(base), ctypes.sizeof(base))
    dominant.waves = 3
    dominant.maxLaneWork = 999
    assert lib.MlaScheduleBetter(ctypes.byref(base), ctypes.byref(dominant))


def test_cache_hit_miss_order_collision_and_threads(native):
    lib, _ = native
    keys = [(t, cores) for cores in CORES for t in HISTORICAL_T]
    for order in (keys, list(reversed(keys)), keys[::2] + keys[1::2]):
        lib.MlaScheduleResetCache()
        for t, cores in order:
            pure = ProjectionSchedule()
            first = ProjectionSchedule()
            second = ProjectionSchedule()
            assert lib.MlaSchedulePlan(t, cores, ctypes.byref(pure)) == 1
            assert lib.MlaScheduleCached(t, cores, ctypes.byref(first)) == 1
            assert lib.MlaScheduleCached(t, cores, ctypes.byref(second)) == 1
            for name in SCHEDULE_FIELDS:
                assert getattr(first, name) == getattr(pure, name) == getattr(second, name), (
                    "cache", t, cores, name)
        stats = lib.MlaScheduleCacheStats()
        assert (stats.hits, stats.misses) == (len(keys), len(keys))

    collision = None
    seen = {}
    for cores in CORES:
        for t in range(1, 4097):
            index = lib.MlaScheduleCacheIndex(t, cores)
            key = (t, cores)
            if index in seen and seen[index] != key:
                collision = (seen[index], key)
                break
            seen[index] = key
        if collision:
            break
    assert collision is not None
    lib.MlaScheduleResetCache()
    for (t, cores) in (collision[0], collision[1], collision[0], collision[0]):
        pure = ProjectionSchedule()
        cached = ProjectionSchedule()
        lib.MlaSchedulePlan(t, cores, ctypes.byref(pure))
        lib.MlaScheduleCached(t, cores, ctypes.byref(cached))
        for name in SCHEDULE_FIELDS:
            assert getattr(cached, name) == getattr(pure, name), ("collision", t, cores, name)
    stats = lib.MlaScheduleCacheStats()
    assert (stats.hits, stats.misses) == (1, 3)

    lib.MlaScheduleResetCache()
    workload = keys * 16

    def invoke(key):
        t, cores = key
        pure = ProjectionSchedule()
        cached = ProjectionSchedule()
        lib.MlaSchedulePlan(t, cores, ctypes.byref(pure))
        lib.MlaScheduleCached(t, cores, ctypes.byref(cached))
        return all(getattr(cached, name) == getattr(pure, name) for name in SCHEDULE_FIELDS)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(invoke, workload))
    stats = lib.MlaScheduleCacheStats()
    assert stats.hits + stats.misses == len(workload)


def test_invalid_inputs(native):
    lib, candidate_array = native
    for t, cores in ((0, 20), (4097, 20), (36, 0)):
        rows = candidate_array()
        assert lib.MlaScheduleEvaluate(t, cores, rows, 6) == 0
        planned = ProjectionSchedule()
        assert lib.MlaSchedulePlan(t, cores, ctypes.byref(planned)) == 1
        assert planned.selection == 3
        assert planned.projectionSplits == 1 and planned.mTile == 128
        cached = ProjectionSchedule()
        assert lib.MlaScheduleCached(t, cores, ctypes.byref(cached)) == 1
        assert cached.selection == 3
    rows = candidate_array()
    assert lib.MlaScheduleEvaluate(36, 20, rows, 5) == 0


def test_large_core_count_arithmetic(native):
    lib, _ = native
    cores = 0xFFFFFFFF
    rows = evaluate(lib, ProjectionScheduleCandidate * 6, 256, cores)
    first = rows[0]
    assert first.schedule.workItems == 14
    assert first.schedule.waves == 1
    assert first.schedule.tail == 14
    assert first.schedule.maxLaneItems == 1
    assert first.schedule.maxLaneWork == 20
    assert math.isclose(first.schedule.utilization, 14 / cores, rel_tol=1e-15)
    for index, row in enumerate(rows):
        assert row.schedule.waves == 1
        assert row.schedule.maxLaneWork > 0
        assert math.isfinite(row.schedule.utilization)
        if index != 0:
            assert row.schedule.selection == 4
    planned = ProjectionSchedule()
    assert lib.MlaSchedulePlan(256, cores, ctypes.byref(planned)) == 1
    assert planned.selection == 0
    assert planned.projectionSplits == 1 and planned.mTile == 128
