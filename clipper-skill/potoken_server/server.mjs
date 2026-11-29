// Loopback-only PO-token provider speaking the bgutil-ytdlp-pot-provider HTTP protocol (GET /ping, POST /get_pot), built on bgutils-js (LuanRT, MIT).
// No cookies, no keys: it only talks to Google's public BotGuard attestation endpoint and returns a token for the content binding yt-dlp gives it.
// Start: NODE_USE_ENV_PROXY=1 node server.mjs [port]     (port default 4416; binds 127.0.0.1 only)
import http from "node:http";
import { JSDOM } from "jsdom";
import { BotGuardClient } from "bgutils-js/botguard";
import { getChallenge, parseChallengeData } from "bgutils-js/botguard";
import { buildURL, getHeaders, base64ToU8, u8ToBase64 } from "bgutils-js/utils";

const PORT = Number(process.argv[2] || process.env.POT_PORT || 4416);
const VERSION = "2.0.2";                       // the plugin only checks the MAJOR version
const REQUEST_KEY = "O43z0dpjhgX20SCx4KAo";   // public WAA request key used by YouTube's web player
const CACHE_MS = 3 * 3600 * 1000;
let cache = null;                              // {minter, at}

async function newMinter(challengeText) {
  let ch;
  if (challengeText) {
    try { ch = parseChallengeData(JSON.parse(challengeText)); } catch { ch = null; }
  }
  if (!ch || !ch.program) ch = await getChallenge({ requestKey: REQUEST_KEY, fetchFunction: fetch });
  const script = ch.interpreterJavascript?.privateDoNotAccessOrElseSafeScriptWrappedValue;
  if (!script || !ch.program || !ch.globalName) throw new Error("incomplete BotGuard challenge");
  const dom = new JSDOM("<!doctype html><html><body></body></html>", { runScripts: "outside-only", url: "https://www.youtube.com/" });
  dom.window.eval(script);
  const client = await BotGuardClient.create({ program: ch.program, globalName: ch.globalName, globalObject: dom.window });
  const webPoSignalOutput = [];
  const botguardResponse = await client.snapshot({ webPoSignalOutput });
  const r = await fetch(buildURL("GenerateIT", false), { method: "POST", headers: getHeaders(), body: JSON.stringify([REQUEST_KEY, botguardResponse]) });
  if (!r.ok) throw new Error("GenerateIT HTTP " + r.status);
  const [integrityToken, ttl] = await r.json();
  // bgutils-js' WebPoMinter.create() rejects the minter because it was made inside jsdom's own realm (`instanceof Function` is false across realms): call it directly.
  const mint = await webPoSignalOutput[0](base64ToU8(integrityToken));
  if (typeof mint !== "function") throw new Error("BotGuard did not return a minter");
  const minter = { mintAsWebsafeString: async (binding) => {
    const out = await mint(new TextEncoder().encode(binding));
    if (!out || typeof out.length !== "number") throw new Error("minter returned no bytes");
    return u8ToBase64(Uint8Array.from(out), true);
  } };
  return { minter, at: Date.now(), ttl };
}

async function getPot(body) {
  if (!body.content_binding) throw new Error("content_binding missing");
  if (body.bypass_cache || !cache || Date.now() - cache.at > CACHE_MS) cache = await newMinter(body.challenge);
  const poToken = await cache.minter.mintAsWebsafeString(body.content_binding);
  return { poToken, contentBinding: body.content_binding, expiresAt: new Date(cache.at + CACHE_MS).toISOString() };
}

http.createServer(async (req, res) => {
  const send = (code, obj) => { res.writeHead(code, { "Content-Type": "application/json" }); res.end(JSON.stringify(obj)); };
  if (req.method === "GET" && req.url === "/ping") return send(200, { server_uptime: process.uptime(), version: VERSION });
  if (req.method === "POST" && req.url === "/get_pot") {
    let raw = ""; for await (const c of req) raw += c;
    try { return send(200, await getPot(JSON.parse(raw || "{}"))); }
    catch (e) { cache = null; return send(200, { error: String(e && e.message || e) }); }
  }
  send(404, { error: "not found" });
}).listen(PORT, "127.0.0.1", () => console.log(`pot provider on 127.0.0.1:${PORT}`));
