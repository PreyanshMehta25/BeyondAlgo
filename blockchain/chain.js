// Local, persistent Ganache chain with graceful shutdown (closing stdin or SIGINT/SIGTERM
// closes the server so the LevelDB state is flushed to disk before the process exits).
const ganache = require("ganache");

const [port, dbPath] = [Number(process.argv[2] || 8545), process.argv[3] || "chaindb"];
const server = ganache.server({
  chain: { chainId: 1337 },
  wallet: { deterministic: true },
  database: { dbPath },
  miner: { instamine: "strict" },
  logging: { quiet: true },
});

let closing = false;
async function shutdown() {
  if (closing) return;
  closing = true;
  try {
    await server.close();
  } finally {
    process.exit(0);
  }
}

server.listen(port, "127.0.0.1", (err) => {
  if (err) {
    console.error(err);
    process.exit(1);
  }
  console.log(`ganache listening on 127.0.0.1:${port} db=${dbPath}`);
});
process.stdin.on("end", shutdown);
process.stdin.on("close", shutdown);
process.stdin.resume();
process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
