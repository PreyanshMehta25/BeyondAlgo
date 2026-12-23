// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

/// @title ExperimentAnchor
/// @notice Append-only registry of Merkle roots that commit to the artifacts of BeyondAlgo
///         experiments. Intended for a local development chain only (no value is transferred).
/// @dev Merkle convention (mirrored by beyondalgo.audit.merkle):
///        leaf     = sha256(0x00 || path || 0x00 || sha256(file))      (computed off-chain)
///        internal = sha256(0x01 || min(a, b) || max(a, b))            (sorted pairs)
///      Domain-separation prefixes prevent second-preimage attacks between leaves and nodes.
contract ExperimentAnchor {
    struct Anchor {
        bytes32 merkleRoot;
        bytes32 manifestHash; // sha256 of the canonical audit manifest JSON
        uint64 leafCount;
        uint64 timestamp;
        uint64 blockNumber;
        address submitter;
    }

    address public immutable owner;
    mapping(bytes32 => Anchor) private _anchors;
    bytes32[] private _ids;

    event ExperimentAnchored(
        bytes32 indexed experimentId,
        bytes32 merkleRoot,
        bytes32 manifestHash,
        uint64 leafCount,
        address indexed submitter
    );

    error NotOwner();
    error AlreadyAnchored(bytes32 experimentId);
    error EmptyRoot();
    error EmptyExperiment();
    error UnknownExperiment(bytes32 experimentId);

    constructor() {
        owner = msg.sender;
    }

    /// @notice Register an experiment's Merkle root. Each identifier can be anchored once.
    function anchor(bytes32 experimentId, bytes32 merkleRoot, bytes32 manifestHash, uint64 leafCount) external {
        if (msg.sender != owner) revert NotOwner();
        if (merkleRoot == bytes32(0)) revert EmptyRoot();
        if (leafCount == 0) revert EmptyExperiment();
        if (_anchors[experimentId].merkleRoot != bytes32(0)) revert AlreadyAnchored(experimentId);
        _anchors[experimentId] = Anchor(
            merkleRoot, manifestHash, leafCount, uint64(block.timestamp), uint64(block.number), msg.sender
        );
        _ids.push(experimentId);
        emit ExperimentAnchored(experimentId, merkleRoot, manifestHash, leafCount, msg.sender);
    }

    function getAnchor(bytes32 experimentId) external view returns (Anchor memory) {
        Anchor memory a = _anchors[experimentId];
        if (a.merkleRoot == bytes32(0)) revert UnknownExperiment(experimentId);
        return a;
    }

    function isAnchored(bytes32 experimentId) external view returns (bool) {
        return _anchors[experimentId].merkleRoot != bytes32(0);
    }

    function experimentCount() external view returns (uint256) {
        return _ids.length;
    }

    function experimentIdAt(uint256 index) external view returns (bytes32) {
        return _ids[index];
    }

    /// @notice Recompute a root from a leaf and its sibling path and compare with the anchor.
    function verifyInclusion(bytes32 experimentId, bytes32 leaf, bytes32[] calldata proof)
        external
        view
        returns (bool)
    {
        bytes32 root = _anchors[experimentId].merkleRoot;
        if (root == bytes32(0)) revert UnknownExperiment(experimentId);
        bytes32 node = leaf;
        for (uint256 i = 0; i < proof.length; i++) {
            bytes32 sib = proof[i];
            node = node < sib
                ? sha256(abi.encodePacked(bytes1(0x01), node, sib))
                : sha256(abi.encodePacked(bytes1(0x01), sib, node));
        }
        return node == root;
    }
}
