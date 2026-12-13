/**
 * How long the user has been away from keyboard and mouse, and whether a full-screen app / game is in front.
 *   Windows  one hidden PowerShell process for the whole run, calling user32 GetLastInputInfo and
 *            shell32 SHQueryUserNotificationState (busy / D3D full screen / presentation) every 2 s
 *   macOS    `ioreg -c IOHIDSystem` (HIDIdleTime)
 *   Linux    `xprintidle` (X11), else GNOME Mutter's IdleMonitor over `gdbus` (Wayland)
 * `null` means "cannot tell" (headless server, unsupported desktop): smart idle then never lends by itself and the
 * dashboard suggests the schedule or manual mode. Tests use `FakeActivity`.
 */
import { type ChildProcess, execFile, spawn } from 'node:child_process';

export interface Activity {
  /** seconds since the last keyboard / mouse input, or null when unknown */
  idleSeconds: number | null;
  /** a full-screen app, game or presentation is in front */
  fullscreen: boolean;
}

export interface ActivityProbe {
  read(): Promise<Activity>;
  readonly kind: string;
  close(): void;
}

export class FakeActivity implements ActivityProbe {
  readonly kind = 'fake';
  constructor(public value: Activity = { idleSeconds: 0, fullscreen: false }) {}
  read(): Promise<Activity> {
    return Promise.resolve({ ...this.value });
  }
  close(): void {}
}

const WIN_SCRIPT = `$ErrorActionPreference='Stop'
Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class NmIdle {
  [StructLayout(LayoutKind.Sequential)] struct LII { public uint cbSize; public uint dwTime; }
  [DllImport("user32.dll")] static extern bool GetLastInputInfo(ref LII p);
  [DllImport("shell32.dll")] static extern int SHQueryUserNotificationState(out int s);
  public static uint IdleMs() { var i = new LII(); i.cbSize = (uint)Marshal.SizeOf(typeof(LII)); if (!GetLastInputInfo(ref i)) return 0; return unchecked((uint)Environment.TickCount - i.dwTime); }
  public static int Quns() { int s; return SHQueryUserNotificationState(out s) == 0 ? s : 0; }
}
'@
while ($true) { [Console]::Out.WriteLine(('{0} {1}' -f [NmIdle]::IdleMs(), [NmIdle]::Quns())); [Console]::Out.Flush(); Start-Sleep -Seconds 2 }`;

/** one "idleMs quns" line of the Windows helper (pure) */
export function parseWinLine(line: string): Activity | undefined {
  const m = /^(\d+)\s+(-?\d+)$/.exec(line.trim());
  if (!m) return undefined;
  const quns = Number(m[2]);
  // QUNS_BUSY (2), QUNS_RUNNING_D3D_FULL_SCREEN (3), QUNS_PRESENTATION_MODE (4)
  return { idleSeconds: Number(m[1]) / 1000, fullscreen: quns === 2 || quns === 3 || quns === 4 };
}

/** `ioreg -c IOHIDSystem` output -> seconds (pure) */
export function parseIoreg(out: string): number | null {
  const m = /"HIDIdleTime"\s*=\s*(\d+)/.exec(out);
  return m ? Number(m[1]) / 1e9 : null;
}

/** gdbus Mutter GetIdletime "(uint64 12345,)" -> seconds (pure) */
export function parseMutter(out: string): number | null {
  const m = /uint64\s+(\d+)/.exec(out);
  return m ? Number(m[1]) / 1000 : null;
}

class WindowsProbe implements ActivityProbe {
  readonly kind = 'windows';
  private proc: ChildProcess | null = null;
  private last: Activity = { idleSeconds: null, fullscreen: false };
  private lastAt = 0;
  private buf = '';
  private closed = false;
  private restarts = 0;

  constructor() {
    this.start();
  }

  private start(): void {
    if (this.closed) return;
    const encoded = Buffer.from(WIN_SCRIPT, 'utf16le').toString('base64');
    const p = spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', encoded], {
      stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true,
    });
    this.proc = p;
    p.stdout?.on('data', (d: Buffer) => {
      this.buf += d.toString();
      const lines = this.buf.split(/\r?\n/);
      this.buf = lines.pop() ?? '';
      for (const l of lines) {
        const a = parseWinLine(l);
        if (a) {
          this.last = a;
          this.lastAt = Date.now();
        }
      }
    });
    p.on('exit', () => {
      this.proc = null;
      if (!this.closed && this.restarts++ < 5) setTimeout(() => this.start(), 3000);
    });
    process.once('exit', () => this.close());
  }

  read(): Promise<Activity> {
    // stale (helper died / not started yet): unknown
    if (Date.now() - this.lastAt > 10_000) return Promise.resolve({ idleSeconds: null, fullscreen: false });
    // the helper reports every 2 s: add the time since its last line
    const idle = this.last.idleSeconds === null ? null : this.last.idleSeconds + (Date.now() - this.lastAt) / 1000;
    return Promise.resolve({ idleSeconds: idle, fullscreen: this.last.fullscreen });
  }

  close(): void {
    this.closed = true;
    try {
      this.proc?.kill();
    } catch {
      /* gone */
    }
  }
}

const runOut = (cmd: string, args: string[]): Promise<string | null> =>
  new Promise((resolve) => execFile(cmd, args, { encoding: 'utf8', timeout: 4000, windowsHide: true }, (e, out) => resolve(e ? null : out)));

class MacProbe implements ActivityProbe {
  readonly kind = 'mac';
  async read(): Promise<Activity> {
    const out = await runOut('ioreg', ['-c', 'IOHIDSystem', '-d', '4']);
    return { idleSeconds: out ? parseIoreg(out) : null, fullscreen: false };
  }
  close(): void {}
}

class LinuxProbe implements ActivityProbe {
  readonly kind = 'linux';
  private how: 'xprintidle' | 'mutter' | 'none' | undefined;
  async read(): Promise<Activity> {
    if (this.how === undefined || this.how === 'xprintidle') {
      const x = await runOut('xprintidle', []);
      if (x && /^\d+/.test(x.trim())) {
        this.how = 'xprintidle';
        return { idleSeconds: Number(x.trim()) / 1000, fullscreen: false };
      }
    }
    if (this.how === undefined || this.how === 'mutter') {
      const g = await runOut('gdbus', ['call', '--session', '--dest', 'org.gnome.Mutter.IdleMonitor', '--object-path', '/org/gnome/Mutter/IdleMonitor/Core', '--method', 'org.gnome.Mutter.IdleMonitor.GetIdletime']);
      const s = g ? parseMutter(g) : null;
      if (s !== null) {
        this.how = 'mutter';
        return { idleSeconds: s, fullscreen: false };
      }
    }
    this.how ??= 'none';
    return { idleSeconds: null, fullscreen: false };
  }
  close(): void {}
}

export function systemActivity(): ActivityProbe {
  if (process.platform === 'win32') return new WindowsProbe();
  if (process.platform === 'darwin') return new MacProbe();
  return new LinuxProbe();
}
