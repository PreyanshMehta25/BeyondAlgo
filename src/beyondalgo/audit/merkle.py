
from __future__ import annotations

import hashlib
from dataclasses import dataclass

LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"


def leaf_hash(path: str, file_digest_hex: str) -> bytes:
    digest = bytes.fromhex(file_digest_hex)
    if len(digest) != 32:
        raise ValueError("file digest must be a 32-byte SHA-256 value")
    if "\x00" in path:
        raise ValueError("path must not contain NUL")
    return hashlib.sha256(LEAF_PREFIX + path.encode("utf-8") + b"\x00" + digest).digest()


def node_hash(a: bytes, b: bytes) -> bytes:
    lo, hi = (a, b) if a < b else (b, a)
    return hashlib.sha256(NODE_PREFIX + lo + hi).digest()


@dataclass(frozen=True)
class MerkleTree:
    leaves: tuple[bytes, ...]
    levels: tuple[tuple[bytes, ...], ...]

    @classmethod
    def build(cls, leaves: list[bytes]) -> "MerkleTree":
        if not leaves:
            raise ValueError("cannot build a Merkle tree without leaves")
        levels = [tuple(leaves)]
        while len(levels[-1]) > 1:
            cur = levels[-1]
            nxt = [node_hash(cur[i], cur[i + 1]) for i in range(0, len(cur) - 1, 2)]
            if len(cur) % 2:
                nxt.append(cur[-1])
            levels.append(tuple(nxt))
        return cls(tuple(leaves), tuple(levels))

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    def proof(self, index: int) -> list[bytes]:
        if not 0 <= index < len(self.leaves):
            raise IndexError("leaf index out of range")
        path: list[bytes] = []
        for level in self.levels[:-1]:
            sib = index ^ 1
            if sib < len(level):
                path.append(level[sib])
            index //= 2
        return path


def verify_proof(leaf: bytes, proof: list[bytes], root: bytes) -> bool:
    node = leaf
    for sib in proof:
        node = node_hash(node, sib)
    return node == root
