import { execFileSync } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = dirname(fileURLToPath(import.meta.url));
const repo = resolve(process.argv[2] ?? join(site, '../..'));
const output = resolve(process.argv[3] ?? join(site, 'dist'));
execFileSync('python3', ['-m', 'room_explorer.pages', '--player-only', output],
  { cwd: repo, stdio: 'inherit' });
