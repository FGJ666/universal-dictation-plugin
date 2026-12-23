import { describe, it, expect, beforeEach, vi } from 'vitest';
import path from 'node:path';

// Record every spawn() call so tests can pin the exact worker launch shape.
const { spawnLog } = vi.hoisted(() => ({
  spawnLog: [] as Array<{
    command: string;
    args: readonly string[];
    options: Record<string, unknown> | undefined;
  }>,
}));

// DictationClient spawns the worker via child_process.spawn; swap in a fake
// that answers `load` (and exits on `shutdown`) so start() resolves, while
// recording the argv/env we hand to uv.
vi.mock('node:child_process', async () => {
  const { EventEmitter } = await import('node:events');
  const { PassThrough } = await import('node:stream');

  type FakeSpawned = import('node:events').EventEmitter & {
    stdin: import('node:stream').PassThrough;
    stdout: import('node:stream').PassThrough;
    stderr: import('node:stream').PassThrough;
    pid: number;
    killed: boolean;
    kill: (signal?: NodeJS.Signals) => boolean;
  };

  const spawn = (command: string, args: readonly string[], options?: Record<string, unknown>) => {
    spawnLog.push({ command, args, options });
    const child = new EventEmitter() as FakeSpawned;
    child.stdin = new PassThrough();
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    child.pid = 4242;
    child.killed = false;
    child.kill = () => {
      child.killed = true;
      return true;
    };
    child.stdin.on('data', (chunk: Buffer) => {
      for (const line of chunk.toString().split('\n')) {
        if (!line.trim()) continue;
        try {
          const msg = JSON.parse(line) as { type?: string };
          if (msg.type === 'load') {
            child.stdout.write(JSON.stringify({ type: 'loaded', load_ms: 1 }) + '\n');
          } else if (msg.type === 'shutdown') {
            child.emit('exit', 0, null);
          }
        } catch {
          // Not JSON — ignore, like a well-behaved worker ignoring noise.
        }
      }
    });
    return child;
  };

  return { spawn, default: { spawn } };
});

import { DictationClient } from './dictation-client.js';

const SERVER = '/install/assets/python/dictation_server.py';

describe('worker spawn (locked uv project environment)', () => {
  beforeEach(() => {
    spawnLog.length = 0;
  });

  it('launches uv against the locked project without ephemeral --with flags', async () => {
    const client = new DictationClient({ serverScript: SERVER, modelPath: '/models/model.bin' });
    await client.start();

    expect(spawnLog).toHaveLength(1);
    const { command, args, options } = spawnLog[0]!;
    expect(command).toBe('uv');
    // The worker runs from the directory shipping pyproject.toml + uv.lock,
    // so uv installs the locked dependency set instead of re-resolving.
    expect(args).toEqual(['run', '--python', '3.13', 'python', '-u', 'dictation_server.py']);
    expect(args).not.toContain('--with');
    expect(options?.cwd).toBe(path.dirname(SERVER));
    expect(options?.stdio).toEqual(['pipe', 'pipe', 'pipe']);
  });

  it('points UV_PROJECT_ENVIRONMENT at <dataDirectory>/venv when a data directory is set', async () => {
    const client = new DictationClient({
      serverScript: SERVER,
      modelPath: '/models/model.bin',
      dataDirectory: '/data/universal-dictation',
    });
    await client.start();

    const env = spawnLog[0]!.options?.env as NodeJS.ProcessEnv | undefined;
    expect(env?.UV_PROJECT_ENVIRONMENT).toBe(path.join('/data/universal-dictation', 'venv'));
    // The parent environment is inherited, not replaced.
    expect(env?.PATH).toBe(process.env.PATH);
  });

  it('leaves the spawn environment untouched when no data directory is given', async () => {
    const client = new DictationClient({ serverScript: SERVER, modelPath: '/models/model.bin' });
    await client.start();

    const env = spawnLog[0]!.options?.env as NodeJS.ProcessEnv | undefined;
    expect(env?.UV_PROJECT_ENVIRONMENT).toBeUndefined();
  });

  it('honors uvExecutable and keeps the direct-python escape hatch', async () => {
    const uvClient = new DictationClient({
      serverScript: SERVER,
      modelPath: '/models/model.bin',
      uvExecutable: '/custom/bin/uv',
    });
    await uvClient.start();
    expect(spawnLog[0]!.command).toBe('/custom/bin/uv');

    spawnLog.length = 0;
    const directClient = new DictationClient({
      serverScript: SERVER,
      modelPath: '/models/model.bin',
      useDirectPython: true,
      pythonExecutable: '/usr/bin/python3',
    });
    await directClient.start();
    expect(spawnLog[0]!.command).toBe('/usr/bin/python3');
    expect(spawnLog[0]!.args).toEqual(['-u', SERVER]);
  });
});