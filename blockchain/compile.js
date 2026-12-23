// Deterministic compilation of ExperimentAnchor.sol with the pinned solc-js (no network access).
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const solc = require("solc");

const srcPath = path.join(__dirname, "contracts", "ExperimentAnchor.sol");
const source = fs.readFileSync(srcPath, "utf8");
const input = {
  language: "Solidity",
  sources: { "ExperimentAnchor.sol": { content: source } },
  settings: {
    optimizer: { enabled: true, runs: 200 },
    evmVersion: "paris",
    metadata: { bytecodeHash: "none" },
    outputSelection: { "*": { "*": ["abi", "evm.bytecode.object", "evm.deployedBytecode.object"] } },
  },
};
const out = JSON.parse(solc.compile(JSON.stringify(input)));
const errors = (out.errors || []).filter((e) => e.severity === "error");
for (const e of out.errors || []) console.error(e.formattedMessage);
if (errors.length) process.exit(1);
const c = out.contracts["ExperimentAnchor.sol"].ExperimentAnchor;
const artifact = {
  contractName: "ExperimentAnchor",
  compiler: solc.version(),
  settings: input.settings,
  sourceSha256: crypto.createHash("sha256").update(source).digest("hex"),
  abi: c.abi,
  bytecode: "0x" + c.evm.bytecode.object,
  deployedBytecode: "0x" + c.evm.deployedBytecode.object,
};
fs.mkdirSync(path.join(__dirname, "build"), { recursive: true });
fs.writeFileSync(path.join(__dirname, "build", "ExperimentAnchor.json"), JSON.stringify(artifact, null, 2) + "\n");
console.log(`compiled with ${artifact.compiler}; bytecode ${artifact.bytecode.length / 2 - 1} bytes`);
