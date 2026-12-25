/**
 * turtle-watch — background turtle watchdog control + flag escalation
 * (turtle_watch plan, W3/W7).
 *
 * - `/turtle-watch start|stop|status|sync|add <T>|rm <T>` controls the
 *   watchdog daemon (`src/strategy/turtle_rev/watchdog.py`) and the
 *   hand-editable watchlist.
 * - Watches `data/turtle_rev/flags/` for FlagFiles; each new flag is
 *   escalated into the session with `pi.sendUserMessage(...,
 *   { deliverAs: "followUp", triggerTurn: true })` so the main agent
 *   wakes, evaluates with live RH quotes, proposes, and routes through
 *   the human per-trade approval gate (AGENTS.md).
 * - Surfaces `flags/daemon_error.json` once (W10).
 *
 * The daemon outlives the session (pidfile governs); this extension
 * only owns the session-scoped flag watcher.
 */
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, watch, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const DAEMON_MODULE = "src.strategy.turtle_rev.watchdog";
const WATCHLIST_MODULE = "src.strategy.turtle_rev.watchlist";
const WATCH_POLL_MS = 3000;

interface Pidfile {
  pid: number;
  started_at?: string;
  status?: string;
  tickers?: string[];
  last_tick?: string;
}

interface FlagFile {
  flag_id?: string;
  created_at?: string;
  ticker?: string;
  trigger?: string;
  dedupe_key?: string;
}

function daemonAlive(pidfile: string): number | null {
  try {
    const data = JSON.parse(readFileSync(pidfile, "utf8")) as Pidfile;
    process.kill(data.pid, 0);
    return data.pid;
  } catch {
    return null;
  }
}

export default function turtleWatch(pi: ExtensionAPI) {
  let root = process.cwd();
  let watcher: { close: () => void } | null = null;
  let seen = new Set<string>();
  let seenFile = "";
  let errorSurfaced = false;

  const paths = () => ({
    flagsDir: join(root, "data", "turtle_rev", "flags"),
    consumedDir: join(root, "data", "turtle_rev", "flags", "consumed"),
    pidfile: join(root, "data", "turtle_rev", "watchdog.pid"),
    statusFile: join(root, "data", "turtle_rev", "watchdog_status.json"),
    watchlist: join(root, "data", "turtle_rev", "watchlist.json"),
    seenFile: join(root, "data", "turtle_rev", "flags", ".seen.json"),
  });

  function loadSeen(): void {
    const p = paths().seenFile;
    try {
      seen = new Set(JSON.parse(readFileSync(p, "utf8")) as string[]);
    } catch {
      seen = new Set();
    }
  }

  function saveSeen(): void {
    const p = paths().seenFile;
    try {
      mkdirSync(join(p, ".."), { recursive: true });
      writeFileSync(p, JSON.stringify([...seen]));
    } catch {
      /* best-effort */
    }
  }

  function escalate(path: string, flag: FlagFile | null): void {
    const ticker = flag?.ticker ?? "?";
    const trigger = flag?.trigger ?? "?";
    const id = flag?.flag_id ?? path.split("/").pop();
    pi.sendUserMessage(
      [
        {
          type: "text",
          text:
            `🐢 TURTLE FLAG [${ticker}] ${trigger} — flag_id ${id}\n` +
            `Flag file: ${path}\n` +
            `Escalation flow (turtle_watch plan W11, AGENTS.md gate):\n` +
            `1. Read the FlagFile + the state JSON at its state_path.\n` +
            `2. Pull LIVE Robinhood quotes (equity + option chain) — never the daemon's synthetic marks.\n` +
            `3. turtle_rev.propose (live quote required), present the proposal to the human.\n` +
            `4. Only on explicit per-trade approval: record_decision + RH order.\n` +
            `5. Move the FlagFile to data/turtle_rev/flags/consumed/ when done.`,
        },
      ],
      { deliverAs: "followUp", triggerTurn: true },
    );
  }

  function scanFlags(): void {
    const { flagsDir } = paths();
    if (!existsSync(flagsDir)) return;
    let names: string[] = [];
    try {
      names = readdirSync(flagsDir).filter((n) => n.endsWith(".json"));
    } catch {
      return;
    }
    for (const name of names) {
      const full = join(flagsDir, name);
      if (name === "daemon_error.json") {
        if (!errorSurfaced && !seen.has("daemon_error")) {
          errorSurfaced = true;
          seen.add("daemon_error");
          saveSeen();
          let msg = "unknown error";
          try {
            const data = JSON.parse(readFileSync(full, "utf8")) as { error?: string };
            msg = data.error ?? msg;
          } catch {
            /* keep default */
          }
          pi.sendUserMessage(
            `🐢 TURTLE WATCHDOG STOPPED — ${msg}\n` +
              `Restart with /turtle-watch start after fixing auth ` +
              `(pi mcp login robinhood-trading if needed).`,
            { deliverAs: "followUp", triggerTurn: true },
          );
          try {
            rmSync(full);
          } catch {
            /* best-effort */
          }
        }
        continue;
      }
      if (seen.has(name)) continue;
      let flag: FlagFile | null = null;
      try {
        flag = JSON.parse(readFileSync(full, "utf8")) as FlagFile;
      } catch {
        /* unreadable — still mark seen to avoid loop */
      }
      seen.add(name);
      saveSeen();
      escalate(full, flag);
    }
  }

  function startWatcher(): void {
    if (watcher) return;
    loadSeen();
    scanFlags(); // surface anything that fired while the session was away
    try {
      const dir = paths().flagsDir;
      mkdirSync(dir, { recursive: true });
      const w = watch(dir, () => scanFlags());
      watcher = { close: () => w.close() };
    } catch {
      /* fs.watch unavailable — polling fallback below */
    }
    const timer = setInterval(scanFlags, WATCH_POLL_MS);
    const prevClose = watcher?.close.bind(watcher);
    watcher = {
      close: () => {
        clearInterval(timer);
        if (prevClose) prevClose();
        watcher = null;
      },
    };
  }

  function stopWatcher(): void {
    if (watcher) {
      watcher.close();
      watcher = null;
    }
  }

  pi.on("session_start", async (_event, ctx) => {
    root = ctx.cwd;
    startWatcher();
  });

  pi.on("session_shutdown", async () => {
    stopWatcher(); // session-scoped resource; the daemon outlives the session
  });

  pi.registerCommand("turtle-watch", {
    description:
      "Turtle watchdog control — start|stop|status|sync|add <TICKER>|rm <TICKER>",
    getArgumentCompletions: (prefix: string) => {
      const subs = ["start", "stop", "status", "sync", "add", "rm"];
      const filtered = subs.filter((s) => s.startsWith(prefix.toLowerCase()));
      return filtered.length ? filtered.map((s) => ({ value: s, label: s })) : null;
    },
    handler: async (args, ctx) => {
      root = ctx.cwd;
      const [sub, ...rest] = (args ?? "").trim().split(/\s+/);
      const p = paths();

      if (sub === "start") {
        const alive = daemonAlive(p.pidfile);
        if (alive) {
          ctx.ui.notify(`turtle-watch already running (pid ${alive})`, "info");
          return;
        }
        mkdirSync(p.flagsDir, { recursive: true });
        const child = spawn(
          "caffeinate",
          ["-i", join(root, ".venv", "bin", "python"), "-m", DAEMON_MODULE],
          { cwd: root, detached: true, stdio: "ignore" },
        );
        child.unref();
        startWatcher();
        ctx.ui.notify("turtle-watch started under caffeinate", "info");
        return;
      }

      if (sub === "stop") {
        const alive = daemonAlive(p.pidfile);
        if (!alive) {
          ctx.ui.notify("turtle-watch is not running", "warning");
          return;
        }
        try {
          process.kill(alive, "SIGTERM");
          ctx.ui.notify(`turtle-watch stopping (pid ${alive})`, "info");
        } catch (err) {
          ctx.ui.notify(`stop failed: ${String(err)}`, "error");
        }
        return;
      }

      if (sub === "status") {
        const alive = daemonAlive(p.pidfile);
        const lines: string[] = [];
        lines.push(alive ? `daemon: RUNNING (pid ${alive})` : "daemon: stopped");
        try {
          const st = JSON.parse(readFileSync(p.statusFile, "utf8")) as Pidfile;
          lines.push(`watching: ${(st.tickers ?? []).join(", ") || "—"}`);
          lines.push(`last tick: ${st.last_tick ?? "—"}`);
        } catch {
          /* no status file yet */
        }
        try {
          const wl = JSON.parse(readFileSync(p.watchlist, "utf8")) as {
            entries?: { ticker: string; source: string; rv_floor_verdict: string; rvol_gate_verdict: string }[];
          };
          const watched = (wl.entries ?? []).filter(
            (e) => e.rv_floor_verdict === "pass" && e.rvol_gate_verdict === "pass",
          );
          lines.push(`watchlist: ${watched.length} gate-pass → ${watched.map((e) => e.ticker).join(", ") || "—"}`);
        } catch {
          lines.push("watchlist: (none)");
        }
        ctx.ui.notify(lines.join("\n"), "info");
        return;
      }

      if (sub === "sync") {
        const extra = rest.length ? ["--tickers", rest.join(",")] : [];
        const res = spawnSync(
          join(root, ".venv", "bin", "python"),
          ["-m", WATCHLIST_MODULE, "--sync", ...extra],
          { cwd: root, encoding: "utf8" },
        );
        const out = (res.stdout || res.stderr || "").trim();
        ctx.ui.notify(`watchlist sync:\n${out || "(no output)"}`,
          res.status === 0 ? "info" : "error");
        return;
      }

      if (sub === "add" || sub === "rm") {
        const ticker = (rest[0] ?? "").trim().toUpperCase();
        if (!ticker) {
          ctx.ui.notify(`usage: /turtle-watch ${sub} <TICKER>`, "warning");
          return;
        }
        let wl: { updated_at?: string; entries: Record<string, unknown>[] };
        try {
          wl = JSON.parse(readFileSync(p.watchlist, "utf8"));
        } catch {
          wl = { entries: [] };
        }
        wl.entries = wl.entries ?? [];
        if (sub === "add") {
          wl.entries = wl.entries.filter(
            (e) => (e.ticker as string) !== ticker,
          );
          wl.entries.push({
            ticker,
            added_at: new Date().toISOString(),
            source: "manual",
            rv_floor_verdict: "",
            rvol_gate_verdict: "",
            gate_checked_at: "",
            reason: "manual add (gates still apply in the daemon)",
          });
        } else {
          wl.entries = wl.entries.filter((e) => (e.ticker as string) !== ticker);
        }
        wl.updated_at = new Date().toISOString();
        mkdirSync(join(p.watchlist, ".."), { recursive: true });
        writeFileSync(p.watchlist, JSON.stringify(wl, null, 2) + "\n");
        ctx.ui.notify(`watchlist ${sub}ded ${ticker}`, "info");
        return;
      }

      ctx.ui.notify(
        "usage: /turtle-watch start|stop|status|sync|add <TICKER>|rm <TICKER>",
        "warning",
      );
    },
  });
}