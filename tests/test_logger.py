"""The batched scalar writer must produce exactly tensorboardX's records."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from tensorboardX import SummaryWriter
from tensorboardX.crc32c import crc32c
from tensorboardX.record_writer import masked_crc32c as tbx_masked_crc32c

from logger import ExperimentLogger
from tb_events import masked_crc32c, scalar_records


def _file_bytes(log_dir):
    (path,) = log_dir.glob("events*")
    return path.read_bytes()


def _records(data):
    """Split a TFRecord file into payloads, checking every checksum."""
    i, out = 0, []
    while i < len(data):
        n = int.from_bytes(data[i : i + 8], "little")
        payload = data[i + 12 : i + 12 + n]
        crcs = [data[i + 8 : i + 12], data[i + 12 + n : i + 16 + n]]
        for crc, body in zip(crcs, (data[i : i + 8], payload), strict=True):
            assert int.from_bytes(crc, "little") == tbx_masked_crc32c(body)
        out.append(payload)
        i += 16 + n
    return out


def test_crc32c_matches_tensorboardx():
    assert crc32c(b"123456789") == 0xE3069283
    rows = np.random.default_rng(0).integers(0, 256, (20, 61), dtype=np.uint8)
    assert masked_crc32c(rows).tolist() == [
        tbx_masked_crc32c(r.tobytes()) for r in rows
    ]


# start steps crossing 0 and every varint length boundary a run can reach
@pytest.mark.parametrize("start", [0, 1, 100, 127, 128, 16_300, 104_750, 2_097_100])
def test_records_match_add_scalar(tmp_path, monkeypatch, start):
    monkeypatch.setattr(time, "time", lambda: 1234.5678)
    rng = np.random.default_rng(start)
    values = rng.normal(size=250).astype(np.float32)
    values[:6] = [0.0, -0.0, np.inf, -np.inf, 1e-42, 3e38]
    series = [
        ("dataset/obs_0", values),
        ("dataset/obs_10", values[::-1]),
        ("dataset/terminated", (values > 1).astype(np.float32)),
        ("x" * 130, values),  # nested lengths need two varint bytes
    ]
    writer = SummaryWriter(log_dir=str(tmp_path))
    for tag, xs in series:
        for t, x in enumerate(xs):
            writer.add_scalar(tag, float(x), start + t)
    writer.close()
    expected = _records(_file_bytes(tmp_path))[1:]  # [0] is the file-version event
    assert _records(scalar_records(series, start, 1234.5678)) == expected


def test_empty_series():
    assert scalar_records([("a", np.zeros(0, np.float32))], 5, 0.0) == b""


@pytest.mark.parametrize("discrete", [False, True])
def test_log_dataset_interleaves_with_add_scalar(tmp_path, discrete):
    """Batched records and tensorboardX's own thread write one valid file."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rng = np.random.default_rng(0)
    logger = ExperimentLogger(str(tmp_path), discrete_obs=discrete)
    T, batches = 50, []
    for i in range(20):
        obs = (
            rng.integers(0, 40, T) if discrete else rng.normal(size=(T, 3)).astype("f")
        )
        batch = SimpleNamespace(
            obs=obs,
            action=rng.normal(size=(T, 2)).astype(np.float32),
            reward=rng.normal(size=T).astype(np.float32),
            terminated=rng.random(T) < 0.1,
            truncated=np.zeros(T, bool),
        )
        batches.append(batch)
        logger.log_dataset(batch, i * T)
        for k in range(30):
            logger.log_scalar("other/x", k, i * T + k)
    logger.close()

    events = EventAccumulator(str(tmp_path), size_guidance={"scalars": 0}).Reload()

    def logged(tag):
        points = events.Scalars(tag)
        return [p.step for p in points], np.array([p.value for p in points], np.float32)

    def column(get):
        return np.concatenate([np.asarray(get(b), np.float32) for b in batches])

    expected = {
        "dataset/action_1": column(lambda b: b.action[:, 1]),
        "dataset/reward": column(lambda b: b.reward),
        "dataset/terminated": column(lambda b: b.terminated),
        "dataset/truncated": column(lambda b: b.truncated),
    }
    if discrete:
        states = column(lambda b: b.obs)
        expected["dataset/state"] = states
        seen = [len(set(states[: i + 1].tolist())) for i in range(len(states))]
        expected["coverage/unique_states"] = np.array(seen, np.float32)
    else:
        expected["dataset/obs_2"] = column(lambda b: b.obs[:, 2])
    for tag, values in expected.items():
        steps, got = logged(tag)
        assert steps == list(range(20 * T)), tag
        np.testing.assert_array_equal(got, values, err_msg=tag)
    assert len(logged("other/x")[0]) == 600
