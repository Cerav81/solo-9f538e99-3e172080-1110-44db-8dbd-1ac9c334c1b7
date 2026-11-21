"""Pause/resume of sessions and the guarantees around it.

* A pause keeps the session id and token sequence but releases its block
  references; only blocks nobody else references are actually reclaimed.
* Resume reuses the still-live blocks verbatim and recomputes K/V only for the
  runs that were reclaimed, at their original absolute positions.  Attention
  and logits are skipped during that recomputation.
* Failed resumes leave the session untouched and allocate nothing.
* A pause can be resumed successfully at most once, and a session deleted while
  a resume is in flight is never resurrected.
* Logits after resume match a full forward to within 1e-5.
"""

from __future__ import annotations

import random
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from app.model import BLOCK_SIZE, Model, ModelConfig
from app.store import (
    BlockStore,
    InsufficientBlocks,
    ResumeConflict,
    SessionNotFound,
    SessionNotPaused,
    SessionPaused,
)


class CountingModel(Model):
    """Records K/V work and full-forward calls separately."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.kv_tokens = 0
        self.kv_calls = 0
        self.forward_calls = 0

    def _qkv(self, tokens, positions):
        self.kv_tokens += int(tokens.shape[0])
        return super()._qkv(tokens, positions)

    def kv_rows(self, tokens, positions):
        self.kv_calls += 1
        return super().kv_rows(tokens, positions)

    def forward(self, tokens, memory=None):
        self.forward_calls += 1
        return super().forward(tokens, memory)


@pytest.fixture
def model():
    return CountingModel(ModelConfig(vocab_size=32, d_model=16, n_heads=2, seed=13))


@pytest.fixture
def store(model):
    return BlockStore(model, max_blocks=8, block_size=BLOCK_SIZE)


def full_logits(model, tokens):
    return model.forward(np.asarray(tokens, dtype=np.int64))[0]


def used(store):
    return store.stats()["used_blocks"]


# --------------------------------------------------------------------- basics


def test_pause_keeps_id_and_tokens_and_frees_blocks(model, store):
    tokens = [1, 2, 3, 4, 5, 6]
    sid = store.create_session(tokens)[0]["session_id"]
    assert used(store) == 2
    res = store.pause(sid)
    assert res.session_id == sid and res.length == len(tokens)
    assert res.blocks_released == 2 and res.blocks_freed == 2
    assert used(store) == 0

    detail = store.get_session(sid)
    assert detail["paused"] is True
    assert detail["tokens"] == tokens
    assert detail["length"] == len(tokens)
    assert detail["blocks"] == []
    assert detail["num_blocks"] == 0
    assert [b["used"] for b in detail["pause"]["blocks"]] == [4, 2]


def test_paused_session_rejects_append_and_fork(store):
    sid = store.create_session([1, 2, 3])[0]["session_id"]
    store.pause(sid)
    with pytest.raises(SessionPaused):
        store.append(sid, [4])
    with pytest.raises(SessionPaused):
        store.fork(sid, 1)
    # Deleting a paused session is allowed.
    res = store.delete(sid)
    assert res.blocks_freed == 0
    with pytest.raises(SessionNotFound):
        store.get_session(sid)


def test_pause_twice_is_a_noop(store):
    sid = store.create_session([1, 2, 3, 4, 5])[0]["session_id"]
    store.pause(sid)
    second = store.pause(sid)
    assert second.blocks_released == 0 and second.blocks_freed == 0
    # The original pause state is intact, so a single resume still works.
    store.resume(sid)
    assert store.get_session(sid)["length"] == 5


def test_pause_only_reclaims_unreferenced_blocks(model, store):
    parent = store.create_session([1, 2, 3, 4, 5, 6])[0]["session_id"]
    child = store.fork(parent, 6).session_id  # shares both blocks
    before = used(store)
    res = store.pause(parent)
    assert res.blocks_freed == 0  # child still holds both
    assert used(store) == before
    # Child is unaffected by the parent's pause.
    r = store.append(child, [7])
    assert np.max(np.abs(r.logits - full_logits(model, [1, 2, 3, 4, 5, 6, 7])[6:])) <= 1e-5


# ---------------------------------------------------------------- resume paths


def test_resume_after_full_reclamation_is_exact(model, store):
    tokens = [3, 1, 4, 1, 5, 9, 2]
    sid = store.create_session(tokens)[0]["session_id"]
    store.pause(sid)
    assert used(store) == 0

    res = store.resume(sid)
    assert res.reused_blocks == 0
    assert res.positions_recomputed == len(tokens)
    assert res.blocks_allocated == 2
    detail = store.get_session(sid)
    assert detail["paused"] is False
    assert [b["used"] for b in detail["blocks"]] == [4, 3]
    assert used(store) == 2

    got = store.append(sid, [7, 8]).logits
    expected = full_logits(model, tokens + [7, 8])
    assert np.max(np.abs(got - expected[len(tokens):])) <= 1e-5


def test_resume_reuses_surviving_blocks_and_recomputes_only_lost_ones(model, store):
    prefix = [1, 2, 3, 4, 5, 6, 7]  # blocks: [0..3], [4..6]
    sid = store.create_session(prefix)[0]["session_id"]
    child = store.fork(sid, 4).session_id  # keeps block0 alive

    original_block0 = store.get_session(sid)["blocks"][0]["block_id"]
    store.pause(sid)
    assert used(store) == 1  # only block0 remains (child owns it)

    model.kv_tokens = 0
    model.kv_calls = 0
    model.forward_calls = 0
    res = store.resume(sid)
    # Exactly the three lost positions were recomputed, with no attention or
    # logits computation.
    assert model.kv_tokens == 3
    assert model.kv_calls == 1
    assert model.forward_calls == 0
    assert res.reused_blocks == 1
    assert res.recomputed_blocks == 1
    assert res.positions_recomputed == 3

    detail = store.get_session(sid)
    assert detail["blocks"][0]["block_id"] == original_block0  # reused in place
    assert [b["used"] for b in detail["blocks"]] == [4, 3]

    # And the logits still match a full forward.
    got = store.append(sid, [8, 9]).logits
    expected = full_logits(model, prefix + [8, 9])
    assert np.max(np.abs(got - expected[len(prefix):])) <= 1e-5


def test_resume_preserves_absolute_positions(model, store):
    tokens = [5, 4, 3, 2, 1, 0, 7, 6, 5]
    sid = store.create_session(tokens)[0]["session_id"]
    child = store.fork(sid, 4).session_id  # block0 survives
    store.pause(sid)
    store.resume(sid)
    _, full = model.forward(np.array(tokens))
    with store._lock:
        sess = store._sessions[sid]
        ks = [store._blocks[r.block_id].k[: r.used] for r in sess.blocks]
        ps = [store._blocks[r.block_id].positions[: r.used] for r in sess.blocks]
    assert np.max(np.abs(np.concatenate(ks) - full.k)) <= 1e-12
    assert list(np.concatenate(ps)) == list(range(len(tokens)))


def test_resume_after_partial_reclamation_between_forks(model, store):
    """Different runs survive depending on which siblings exist."""
    tokens = [2, 4, 6, 8, 1, 3, 5, 7, 9, 0]  # 3 blocks: 4,4,2
    sid = store.create_session(tokens)[0]["session_id"]
    keep_mid = store.fork(sid, 8).session_id  # references blocks 0 and 1
    # drop the fork's reference to block1 by forking only 4 from it
    store.fork(keep_mid, 4)
    store.delete(keep_mid)
    # Now only block0 is shared with nothing; block2 is exclusive to sid.
    store.pause(sid)
    # Free everything that remains, so resume must rebuild all three runs.
    for s in store.list_sessions():
        if s["session_id"] != sid:
            store.delete(s["session_id"])
    assert used(store) == 0

    res = store.resume(sid)
    assert res.recomputed_blocks == 3
    got = store.append(sid, [1]).logits
    expected = full_logits(model, tokens + [1])
    assert np.max(np.abs(got - expected[-1:])) <= 1e-5


def test_resume_recomputes_a_run_freed_by_a_sibling_before_resume(model, store):
    tokens = [1, 2, 3, 4, 5, 6, 7]
    sid = store.create_session(tokens)[0]["session_id"]
    child = store.fork(sid, 4).session_id  # keeps block0 alive
    store.pause(sid)
    store.delete(child)  # now nothing survives from the pause
    res = store.resume(sid)
    assert res.reused_blocks == 0
    assert res.recomputed_blocks == 2
    assert res.positions_recomputed == 7
    got = store.append(sid, [8]).logits
    expected = full_logits(model, tokens + [8])
    assert np.max(np.abs(got - expected[-1:])) <= 1e-5


def test_pause_resume_of_empty_session(model, store):
    sid = store.create_session([])[0]["session_id"]
    store.pause(sid)
    assert store.get_session(sid)["paused"] is True
    res = store.resume(sid)
    assert res.blocks_allocated == 0 and res.reused_blocks == 0
    got = store.append(sid, [1, 2]).logits
    expected = full_logits(model, [1, 2])
    assert np.max(np.abs(got - expected)) <= 1e-5


# ------------------------------------------------------------------ failures


def test_resume_not_paused_is_rejected_without_change(store):
    sid = store.create_session([1, 2, 3])[0]["session_id"]
    with pytest.raises(SessionNotPaused):
        store.resume(sid)
    with pytest.raises(SessionNotFound):
        store.resume("nope")
    assert store.get_session(sid)["length"] == 3


def test_resume_twice_fails_and_session_stays_usable(model, store):
    tokens = [1, 2, 3, 4, 5]
    sid = store.create_session(tokens)[0]["session_id"]
    store.pause(sid)
    store.resume(sid)
    with pytest.raises(SessionNotPaused):
        store.resume(sid)
    assert used(store) == 2
    got = store.append(sid, [6]).logits
    expected = full_logits(model, tokens + [6])
    assert np.max(np.abs(got - expected[-1:])) <= 1e-5


def test_resume_without_enough_blocks_409_and_no_new_blocks(model):
    store = BlockStore(model, max_blocks=2, block_size=4)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 blocks
    sid = store.create_session(tokens)[0]["session_id"]
    store.pause(sid)
    # Occupy every block with another session between pause and resume.
    other = store.create_session([9, 9, 9, 9, 9])[0]["session_id"]  # 2 blocks
    before = used(store)
    with pytest.raises(InsufficientBlocks) as exc:
        store.resume(sid)
    assert exc.value.required == 2
    assert exc.value.available == 0
    assert used(store) == before  # unchanged
    detail = store.get_session(sid)
    assert detail["paused"] is True
    assert detail["blocks"] == []
    assert detail["tokens"] == tokens

    # Once capacity is available a retry succeeds.
    store.delete(other)
    res = store.resume(sid)
    assert res.blocks_allocated == 2
    assert used(store) == 2


def test_resume_failure_leaves_no_new_blocks_and_can_retry(model):
    store = BlockStore(model, max_blocks=2, block_size=4)
    sid = store.create_session([1, 2, 3, 4, 5, 6])[0]["session_id"]  # 2 blocks
    store.pause(sid)
    # One of the two blocks is taken by another session: only 1 free remains.
    other = store.create_session([7, 8, 9, 0])[0]["session_id"]  # 1 block
    before = used(store)
    with pytest.raises(InsufficientBlocks) as exc:
        store.resume(sid)
    assert exc.value.required == 2 and exc.value.available == 1
    assert used(store) == before
    assert store.get_session(sid)["paused"] is True

    # Freeing that block makes a retry succeed.
    store.delete(other)
    assert store.resume(sid).blocks_allocated == 2
    assert used(store) == 2


def test_deleted_during_inflight_resume_is_not_recreated(model, store):
    """A session deleted while its resume is computing must stay deleted."""
    tokens = [1, 2, 3, 4, 5, 6]
    sid = store.create_session(tokens)[0]["session_id"]
    store.pause(sid)

    started = threading.Event()
    release = threading.Event()
    original_kv_rows = model.kv_rows

    def slow_kv_rows(tokens_, positions_):
        started.set()
        release.wait(timeout=5)
        return original_kv_rows(tokens_, positions_)

    model.kv_rows = slow_kv_rows
    box = {}

    def do_resume():
        try:
            box["result"] = store.resume(sid)
        except Exception as exc:  # noqa: BLE001 - recorded for the assertion
            box["error"] = exc

    t = threading.Thread(target=do_resume)
    t.start()
    assert started.wait(timeout=5)
    store.delete(sid)
    release.set()
    t.join(timeout=5)

    model.kv_rows = original_kv_rows
    assert isinstance(box.get("error"), (SessionNotFound, ResumeConflict))
    with pytest.raises(SessionNotFound):
        store.get_session(sid)
    assert used(store) == 0


def test_reclaimed_reuse_during_inflight_resume_conflicts_then_retry_succeeds(model):
    """If a block planned for reuse disappears mid-resume, fail then retry."""
    store = BlockStore(model, max_blocks=8, block_size=4)
    tokens = [1, 2, 3, 4, 5, 6, 7]
    sid = store.create_session(tokens)[0]["session_id"]
    child = store.fork(sid, 4).session_id  # keeps block0 alive
    store.pause(sid)  # block1 reclaimed; block0 still alive via child

    started = threading.Event()
    release = threading.Event()
    original_kv_rows = model.kv_rows

    def slow_kv_rows(tokens_, positions_):
        started.set()
        release.wait(timeout=5)
        return original_kv_rows(tokens_, positions_)

    model.kv_rows = slow_kv_rows
    box = {}

    def do_resume():
        try:
            box["result"] = store.resume(sid)
        except Exception as exc:  # noqa: BLE001
            box["error"] = exc

    t = threading.Thread(target=do_resume)
    t.start()
    assert started.wait(timeout=5)
    store.delete(child)  # frees block0 mid-resume
    release.set()
    t.join(timeout=5)

    model.kv_rows = original_kv_rows
    assert isinstance(box.get("error"), ResumeConflict)
    detail = store.get_session(sid)
    assert detail["paused"] is True and detail["blocks"] == []
    assert used(store) == 0

    # The retry sees both runs as gone and rebuilds everything.
    res = store.resume(sid)
    assert res.reused_blocks == 0
    got = store.append(sid, [8]).logits
    expected = full_logits(model, tokens + [8])
    assert np.max(np.abs(got - expected[-1:])) <= 1e-5


# ------------------------------------------------------------- concurrency


def test_other_sessions_work_while_resume_is_in_flight(model):
    store = BlockStore(model, max_blocks=8, block_size=4)
    sid = store.create_session([1, 2, 3, 4, 5])[0]["session_id"]
    other = store.create_session([6, 7])[0]["session_id"]
    store.pause(sid)

    started = threading.Event()
    release = threading.Event()
    original_kv_rows = model.kv_rows

    def slow_kv_rows(tokens_, positions_):
        started.set()
        release.wait(timeout=5)
        return original_kv_rows(tokens_, positions_)

    model.kv_rows = slow_kv_rows
    t = threading.Thread(target=lambda: store.resume(sid))
    t.start()
    assert started.wait(timeout=5)

    # While the resume computes, another session can append, and a third can be
    # created and deleted.
    r = store.append(other, [8, 9])
    assert np.max(np.abs(r.logits - full_logits(model, [6, 7, 8, 9])[2:])) <= 1e-5
    tmp = store.create_session([10, 11, 12, 13])[0]["session_id"]
    store.delete(tmp)

    release.set()
    t.join(timeout=5)
    model.kv_rows = original_kv_rows
    assert store.get_session(sid)["paused"] is False


def test_concurrent_resumes_succeed_at_most_once(model, store):
    sid = store.create_session([1, 2, 3, 4, 5, 6])[0]["session_id"]
    store.pause(sid)

    def attempt(_):
        try:
            store.resume(sid)
            return "ok"
        except (SessionNotPaused, ResumeConflict):
            return "rejected"

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(attempt, range(8)))

    assert outcomes.count("ok") == 1
    assert used(store) == 2
    assert store.get_session(sid)["paused"] is False


def test_concurrent_append_and_pause_is_serializable(model, store):
    tokens = [1, 2, 3, 4]
    for seed in range(40):
        rng = random.Random(seed)
        sid = store.create_session(tokens)[0]["session_id"]
        ops = ["append", "pause", "append", "pause"]
        rng.shuffle(ops)

        def do(kind):
            if kind == "pause":
                store.pause(sid)
                return "pause"
            try:
                store.append(sid, [9])
                return "append"
            except SessionPaused:
                return "paused"

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(do, ops))
        assert results.count("pause") >= 1
        detail = store.get_session(sid)
        # Tokens only ever grew, and the session is either paused (no blocks)
        # or consistent.
        assert detail["tokens"][: len(tokens)] == tokens
        if detail["paused"]:
            assert detail["blocks"] == []
        else:
            assert sum(b["used"] for b in detail["blocks"]) == detail["length"]
        store.delete(sid)
        assert used(store) == 0


def test_pause_resume_under_concurrent_load_keeps_invariants(model, store):
    """Mixed workload: pauses/resumes interleaved with forks/appends/deletes."""
    rng = random.Random(7)
    root = store.create_session([1, 2, 3, 4, 5, 6])[0]["session_id"]
    sids = [root] + [store.fork(root, 4).session_id for _ in range(3)]

    def work(i):
        sid = sids[i % len(sids)]
        rng = random.Random(i)
        for _ in range(6):
            op = rng.choice(["append", "pause", "resume", "fork", "delete"])
            try:
                if op == "append":
                    store.append(sid, [rng.randrange(32)])
                elif op == "pause":
                    store.pause(sid)
                elif op == "resume":
                    store.resume(sid)
                elif op == "fork":
                    store.fork(sid, rng.randrange(store.get_session(sid)["length"] + 1))
                else:
                    store.delete(sid)
                    return
            except (
                SessionPaused,
                SessionNotPaused,
                ResumeConflict,
                InsufficientBlocks,
                SessionNotFound,
            ):
                pass

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(work, range(6)))

    with store._lock:
        counts = {}
        for sess in store._sessions.values():
            if sess.paused:
                assert sess.blocks == [] and sess.pause is not None
                continue
            assert sum(r.used for r in sess.blocks) == sess.length
            for ref in sess.blocks:
                counts[ref.block_id] = counts.get(ref.block_id, 0) + 1
                assert store._blocks[ref.block_id].written >= ref.used
        for block_id, block in store._blocks.items():
            assert block.refs == counts.get(block_id, 0)
            assert block.refs > 0
