"""Reference-counted KV block storage shared by sessions.

A *block* is the allocation unit: it holds the K/V rows of at most
``BLOCK_SIZE`` (4) absolute positions.  A *session* is an ordered list of
references into blocks together with how many positions of each block it uses.
Blocks are append-only and immutable once written, which is what lets a fork
point at its parent's blocks without copying any tensor data.

A session can be *paused*: it keeps its id and token sequence but drops all of
its block references, so blocks nobody else references are reclaimed for other
sessions.  Resuming the same id re-attaches the blocks that still exist (their
stored rows are reused verbatim) and recomputes K/V rows only for the blocks
that were reclaimed, at their original absolute positions.  Attention and
logits are not computed while restoring the cache.

All mutating operations take a single re-entrant lock.  Every call is therefore
applied atomically, and concurrent fork/append/delete calls are equivalent to
some serial ordering of those same calls.  A resume does its potentially
expensive K/V recomputation *outside* the lock, then commits under the lock,
so other sessions can keep appending or deleting while a resume is in flight.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field

import numpy as np

from .model import BLOCK_SIZE, KV, Model


class SessionNotFound(KeyError):
    """Raised when a session id is unknown."""


class InsufficientBlocks(Exception):
    """Raised when an append or resume cannot be satisfied within the budget."""

    def __init__(
        self,
        required: int,
        available: int,
        max_blocks: int,
        action: str = "append",
    ) -> None:
        super().__init__(
            f"{action} needs {required} new block(s), only {available} of "
            f"{max_blocks} are free"
        )
        self.required = required
        self.available = available
        self.max_blocks = max_blocks
        self.action = action


class InvalidRequest(ValueError):
    """Raised for requests that are well-formed but semantically invalid."""


class SessionPaused(Exception):
    """Raised when appending to or forking a paused session.

    A paused session keeps its id and tokens but holds no block references, so
    it must be resumed before it can grow or be forked.
    """

    def __init__(self, session_id: str) -> None:
        super().__init__(f"session {session_id} is paused; resume it first")
        self.session_id = session_id


class SessionNotPaused(Exception):
    """Raised when resuming an active or unknown paused state."""

    def __init__(self, session_id: str, reason: str) -> None:
        super().__init__(f"cannot resume session {session_id}: {reason}")
        self.session_id = session_id
        self.reason = reason


class ResumeConflict(Exception):
    """Raised when a resume cannot be committed against the current state.

    The session is left untouched and no blocks are allocated.  The request may
    be retried; a later attempt may find the reclaimed blocks missing and
    recompute them, or may find enough free blocks.
    """

    def __init__(self, session_id: str, reason: str) -> None:
        super().__init__(f"cannot resume session {session_id}: {reason}")
        self.session_id = session_id
        self.reason = reason


@dataclass
class _Block:
    id: int
    k: np.ndarray
    v: np.ndarray
    positions: np.ndarray
    written: int = 0
    refs: int = 1


@dataclass(frozen=True)
class BlockRef:
    """One session's view of a block: how many leading positions it uses."""

    block_id: int
    used: int


@dataclass
class PauseState:
    """What a paused session remembers so it can be resumed in place.

    ``blocks`` is the session's block map as it was immediately before the
    pause.  The original block ids let a resume re-attach any run that is still
    alive and recompute only the runs that were reclaimed, at the same absolute
    positions.
    """

    generation: int
    blocks: list[BlockRef]


@dataclass
class Session:
    id: str
    tokens: list[int]
    blocks: list[BlockRef] = field(default_factory=list)
    length: int = 0
    paused: bool = False
    pause: PauseState | None = None


@dataclass
class AppendResult:
    session_id: str
    start_position: int
    positions: list[int]
    logits: np.ndarray
    blocks_allocated: int
    length: int


@dataclass
class ForkResult:
    session_id: str
    parent_id: str
    length: int
    shared_blocks: int


@dataclass
class DeleteResult:
    session_id: str
    blocks_freed: int
    blocks_used: int


@dataclass
class PauseResult:
    session_id: str
    length: int
    blocks_released: int
    blocks_freed: int


@dataclass
class ResumeResult:
    session_id: str
    length: int
    reused_blocks: int
    recomputed_blocks: int
    blocks_allocated: int
    positions_recomputed: int


class BlockStore:
    """Owns all model K/V blocks and visible session metadata."""

    def __init__(
        self,
        model: Model,
        max_blocks: int,
        block_size: int = BLOCK_SIZE,
    ) -> None:
        if max_blocks < 0:
            raise ValueError("max_blocks must be non-negative")
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self._model = model
        self._max_blocks = max_blocks
        self._block_size = block_size
        self._lock = threading.RLock()
        self._blocks: dict[int, _Block] = {}
        self._sessions: dict[str, Session] = {}
        self._next_block_id = 0
        # Bumped on every pause.  A resume carries the generation it observed,
        # so a restart (or a concurrent second resume) can never commit against
        # a pause it does not own.
        self._pause_generation = 0

    # ------------------------------------------------------------------ reads

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def max_blocks(self) -> int:
        return self._max_blocks

    def stats(self) -> dict:
        with self._lock:
            used = len(self._blocks)
            return {
                "block_size": self._block_size,
                "max_blocks": self._max_blocks,
                "used_blocks": used,
                "free_blocks": self._max_blocks - used,
                "cached_positions": sum(b.written for b in self._blocks.values()),
                "shared_blocks": sum(1 for b in self._blocks.values() if b.refs > 1),
                "sessions": len(self._sessions),
            }

    def list_sessions(self) -> list[dict]:
        with self._lock:
            return [self._session_summary_locked(s) for s in self._sessions.values()]

    def get_session(self, session_id: str, include_tokens: bool = True) -> dict:
        with self._lock:
            sess = self._get_locked(session_id)
            info = self._session_summary_locked(sess)
            info["blocks"] = [
                {
                    "block_id": ref.block_id,
                    "used": ref.used,
                    "shared_by": self._blocks[ref.block_id].refs,
                }
                for ref in sess.blocks
            ]
            if sess.paused:
                info["pause"] = {
                    "generation": sess.pause.generation,
                    "blocks": [
                        {"block_id": ref.block_id, "used": ref.used}
                        for ref in sess.pause.blocks
                    ],
                }
            if include_tokens:
                info["tokens"] = list(sess.tokens)
            return info

    # -------------------------------------------------------------- mutations

    def create_session(
        self, tokens: list[int] | None = None
    ) -> tuple[dict, AppendResult | None]:
        """Create a session, optionally prefilled with ``tokens``.

        Returns the session summary plus the prefill's :class:`AppendResult`
        (or ``None`` when no tokens were supplied).
        """
        tokens = list(tokens or [])
        self._validate_tokens(tokens)
        session_id = uuid.uuid4().hex
        sess = Session(id=session_id, tokens=[], length=0)
        with self._lock:
            # Build the prefill first; only publish the session once it has
            # succeeded, so a rejected prefill leaves neither a session nor
            # leaked blocks behind.
            appended = self._append_locked(sess, tokens) if tokens else None
            self._sessions[session_id] = sess
            return self._session_summary_locked(sess), appended

    def append(self, session_id: str, tokens: list[int]) -> AppendResult:
        tokens = list(tokens)
        if not tokens:
            raise InvalidRequest("tokens must contain at least one token id")
        self._validate_tokens(tokens)
        with self._lock:
            sess = self._get_locked(session_id)
            if sess.paused:
                raise SessionPaused(session_id)
            return self._append_locked(sess, tokens)

    def fork(self, session_id: str, prefix_length: int) -> ForkResult:
        with self._lock:
            parent = self._get_locked(session_id)
            if parent.paused:
                raise SessionPaused(session_id)
            if prefix_length < 0 or prefix_length > parent.length:
                raise InvalidRequest(
                    f"prefix_length must be between 0 and {parent.length}"
                )
            refs: list[BlockRef] = []
            remaining = prefix_length
            for ref in parent.blocks:
                if remaining <= 0:
                    break
                take = min(ref.used, remaining)
                refs.append(BlockRef(ref.block_id, take))
                remaining -= take

            # Referenced blocks are shared, never copied: no new block, and
            # the global occupancy is unchanged.
            for ref in refs:
                self._blocks[ref.block_id].refs += 1

            child = Session(
                id=uuid.uuid4().hex,
                tokens=list(parent.tokens[:prefix_length]),
                blocks=refs,
                length=prefix_length,
            )
            self._sessions[child.id] = child
            return ForkResult(
                session_id=child.id,
                parent_id=session_id,
                length=child.length,
                shared_blocks=len(refs),
            )

    def delete(self, session_id: str) -> DeleteResult:
        with self._lock:
            sess = self._get_locked(session_id)
            # Deleting a paused session is allowed: it owns no blocks, so only
            # its id and token sequence disappear.
            del self._sessions[session_id]
            freed = 0
            for ref in sess.blocks:
                block = self._blocks[ref.block_id]
                block.refs -= 1
                if block.refs == 0:
                    del self._blocks[block.id]
                    freed += 1
            return DeleteResult(
                session_id=session_id,
                blocks_freed=freed,
                blocks_used=len(self._blocks),
            )

    def pause(self, session_id: str) -> PauseResult:
        """Release a session's block references, keeping its id and tokens.

        Only blocks that no other session references are actually reclaimed;
        shared blocks stay alive for their other owners.  The session records
        its pre-pause block map so :meth:`resume` can put it back together.
        Pausing an already paused session is a no-op (and cannot be resumed
        twice).
        """
        with self._lock:
            sess = self._get_locked(session_id)
            if sess.paused:
                return PauseResult(
                    session_id=session_id,
                    length=sess.length,
                    blocks_released=0,
                    blocks_freed=0,
                )

            self._pause_generation += 1
            old_refs = list(sess.blocks)
            freed = self._release_refs_locked(old_refs)
            sess.pause = PauseState(generation=self._pause_generation, blocks=old_refs)
            sess.blocks = []
            sess.paused = True
            return PauseResult(
                session_id=session_id,
                length=sess.length,
                blocks_released=len(old_refs),
                blocks_freed=freed,
            )

    def resume(self, session_id: str) -> ResumeResult:
        """Re-attach a paused session's blocks, recomputing reclaimed ones.

        The plan and any K/V recomputation happen outside the lock, so other
        sessions can append or delete concurrently.  The plan is then committed
        under the lock, but only if the pause is still the one we observed and
        every block the plan intends to *reuse* still exists with the expected
        content.  Otherwise :class:`ResumeConflict` is raised and nothing is
        changed; the caller may retry.  A session deleted while a resume was in
        flight is not recreated.
        """
        with self._lock:
            sess = self._get_locked(session_id)
            if not sess.paused or sess.pause is None:
                raise SessionNotPaused(session_id, "session is not paused")
            generation = sess.pause.generation
            paused_blocks = list(sess.pause.blocks)
            tokens = list(sess.tokens)
            length = sess.length
            # A run survives only if its block still exists and still holds the
            # rows the paused session needs.  Surviving blocks are immutable for
            # those rows (a block is only ever extended in place by an exclusive
            # owner, and the pause removed this session's reference), so reusing
            # their rows is exact.
            reusable_ids = {
                ref.block_id
                for ref in paused_blocks
                if ref.block_id in self._blocks
                and self._blocks[ref.block_id].written >= ref.used
            }

        # Recompute K/V only for the runs that are gone.  These rows are
        # self-contained: a token's K/V depends only on the token and its
        # absolute position.  This deliberately skips attention and logits, and
        # runs outside the lock so other sessions can keep working.
        rebuild: dict[int, KV] = {}  # start position -> fresh rows
        pos = 0
        for ref in paused_blocks:
            start, end = pos, pos + ref.used
            if ref.block_id not in reusable_ids:
                rebuild[start] = self._model.kv_rows(
                    np.asarray(tokens[start:end], dtype=np.int64),
                    np.arange(start, end, dtype=np.int64),
                )
            pos = end

        with self._lock:
            sess = self._get_locked(session_id)
            if not sess.paused or sess.pause is None:
                raise ResumeConflict(session_id, "session is no longer paused")
            if sess.pause.generation != generation:
                raise ResumeConflict(session_id, "pause state changed during resume")
            if sess.length != length or sess.tokens != tokens:
                raise ResumeConflict(session_id, "session changed during resume")

            # Re-verify every block we planned to reuse.  If one was reclaimed
            # while we were computing, the plan is stale; fail without
            # allocating anything so the caller can retry (the retry will
            # recompute that run from the session's tokens).  The stored rows
            # must also still describe the absolute positions they did before
            # the pause.
            pos = 0
            for ref in paused_blocks:
                start, end = pos, pos + ref.used
                pos = end
                if ref.block_id not in reusable_ids:
                    continue
                block = self._blocks.get(ref.block_id)
                if (
                    block is None
                    or block.written < ref.used
                    or not np.array_equal(
                        block.positions[: ref.used],
                        np.arange(start, end, dtype=np.int64),
                    )
                ):
                    raise ResumeConflict(
                        session_id,
                        "a reused block was reclaimed or changed during resume; retry",
                    )

            needed = sum(
                (ref.used + self._block_size - 1) // self._block_size
                for ref in paused_blocks
                if ref.block_id not in reusable_ids
            )
            available = self._max_blocks - len(self._blocks)
            if needed > available:
                raise InsufficientBlocks(needed, available, self._max_blocks, "resume")

            # Commit.  Attach reused runs by bumping their refcounts and write
            # rebuilt rows into fresh blocks.  Nothing before this point has
            # mutated shared state, so a failure leaves no trace.
            refs: list[BlockRef] = []
            attached: list[int] = []  # blocks whose refcount we bumped
            created: list[int] = []  # blocks allocated during this commit
            recomputed_blocks = 0
            reused_blocks = 0
            positions_recomputed = 0
            pos = 0
            try:
                for ref in paused_blocks:
                    start, end = pos, pos + ref.used
                    pos = end
                    if ref.block_id in reusable_ids:
                        self._blocks[ref.block_id].refs += 1
                        attached.append(ref.block_id)
                        refs.append(BlockRef(ref.block_id, ref.used))
                        reused_blocks += 1
                        continue
                    rows = rebuild[start]
                    offset = 0
                    while offset < ref.used:
                        take = min(self._block_size, ref.used - offset)
                        block = self._new_block_locked()
                        created.append(block.id)
                        block.k[:take] = rows.k[offset : offset + take]
                        block.v[:take] = rows.v[offset : offset + take]
                        block.positions[:take] = rows.positions[offset : offset + take]
                        block.written = take
                        refs.append(BlockRef(block.id, take))
                        offset += take
                        recomputed_blocks += 1
                    positions_recomputed += ref.used
            except BaseException:
                # Defensive: undo a half-built commit so the failure leaves the
                # session untouched and no new blocks behind.
                for block_id in created:
                    self._blocks.pop(block_id, None)
                for block_id in attached:
                    self._blocks[block_id].refs -= 1
                raise

            sess.blocks = refs
            sess.paused = False
            sess.pause = None
            return ResumeResult(
                session_id=session_id,
                length=sess.length,
                reused_blocks=reused_blocks,
                recomputed_blocks=recomputed_blocks,
                blocks_allocated=needed,
                positions_recomputed=positions_recomputed,
            )

    # ---------------------------------------------------------------- private

    def _release_refs_locked(self, refs: list[BlockRef]) -> int:
        """Drop one reference to each block in ``refs``; return blocks freed."""
        freed = 0
        for ref in refs:
            block = self._blocks[ref.block_id]
            block.refs -= 1
            if block.refs == 0:
                del self._blocks[block.id]
                freed += 1
        return freed

    def _get_locked(self, session_id: str) -> Session:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise SessionNotFound(session_id) from None

    def _validate_tokens(self, tokens: list[int]) -> None:
        vocab = self._model.cfg.vocab_size
        for t in tokens:
            if not isinstance(t, (int, np.integer)) or isinstance(t, bool):
                raise InvalidRequest(f"token id {t!r} is not an integer")
            if t < 0 or t >= vocab:
                raise InvalidRequest(
                    f"token id {t} out of range [0, {vocab})"
                )

    def _new_block_locked(self) -> _Block:
        cfg = self._model.cfg
        nh, dh = cfg.n_heads, cfg.d_head
        block = _Block(
            id=self._next_block_id,
            k=np.zeros((self._block_size, nh, dh), dtype=np.float64),
            v=np.zeros((self._block_size, nh, dh), dtype=np.float64),
            positions=np.full((self._block_size,), -1, dtype=np.int64),
        )
        self._next_block_id += 1
        self._blocks[block.id] = block
        return block

    def _session_kv_locked(self, sess: Session) -> KV:
        cfg = self._model.cfg
        if not sess.blocks:
            return KV(
                k=np.zeros((0, cfg.n_heads, cfg.d_head)),
                v=np.zeros((0, cfg.n_heads, cfg.d_head)),
                positions=np.zeros((0,), dtype=np.int64),
            )
        ks, vs, ps = [], [], []
        for ref in sess.blocks:
            block = self._blocks[ref.block_id]
            ks.append(block.k[: ref.used])
            vs.append(block.v[: ref.used])
            ps.append(block.positions[: ref.used])
        return KV(
            k=np.concatenate(ks, axis=0),
            v=np.concatenate(vs, axis=0),
            positions=np.concatenate(ps, axis=0),
        )

    def _tail_free_locked(self, sess: Session) -> int:
        """Free slots in the last block that this session may safely extend.

        A block can be extended in place only when this session is its only
        owner and no rows exist past this session's view.  Otherwise a fork (or
        a deleted sibling) makes appending in place either corrupt shared state
        or overwrite rows that belong to a different continuation.
        """
        if not sess.blocks:
            return 0
        ref = sess.blocks[-1]
        block = self._blocks[ref.block_id]
        if block.refs != 1 or block.written != ref.used:
            return 0
        return self._block_size - ref.used

    def _append_locked(self, sess: Session, tokens: list[int]) -> AppendResult:
        n = len(tokens)
        start = sess.length

        tail_free = self._tail_free_locked(sess)
        overflow = max(0, n - tail_free)
        blocks_needed = (overflow + self._block_size - 1) // self._block_size
        available = self._max_blocks - len(self._blocks)
        if blocks_needed > available:
            # Rejection happens before any state is touched: the session and
            # the block table are exactly as they were.
            raise InsufficientBlocks(blocks_needed, available, self._max_blocks)

        memory = self._session_kv_locked(sess)
        logits, full_kv = self._model.forward(
            np.asarray(tokens, dtype=np.int64), memory
        )
        new_kv = full_kv.tail(n)

        cursor = 0
        take = min(n, tail_free)
        if take:
            ref = sess.blocks[-1]
            block = self._blocks[ref.block_id]
            end = ref.used + take
            block.k[ref.used:end] = new_kv.k[cursor : cursor + take]
            block.v[ref.used:end] = new_kv.v[cursor : cursor + take]
            block.positions[ref.used:end] = new_kv.positions[cursor : cursor + take]
            block.written = max(block.written, end)
            sess.blocks[-1] = BlockRef(block.id, end)
            cursor += take

        allocated = 0
        while cursor < n:
            chunk = min(self._block_size, n - cursor)
            block = self._new_block_locked()
            block.k[:chunk] = new_kv.k[cursor : cursor + chunk]
            block.v[:chunk] = new_kv.v[cursor : cursor + chunk]
            block.positions[:chunk] = new_kv.positions[cursor : cursor + chunk]
            block.written = chunk
            sess.blocks.append(BlockRef(block.id, chunk))
            cursor += chunk
            allocated += 1

        sess.tokens.extend(tokens)
        sess.length += n
        return AppendResult(
            session_id=sess.id,
            start_position=start,
            positions=list(range(start, start + n)),
            logits=logits,
            blocks_allocated=allocated,
            length=sess.length,
        )

    def _session_summary_locked(self, sess: Session) -> dict:
        return {
            "session_id": sess.id,
            "length": sess.length,
            "paused": sess.paused,
            "num_blocks": len(sess.blocks),
            "shared_blocks": sum(
                1
                for ref in sess.blocks
                if self._blocks[ref.block_id].refs > 1
            ),
        }
