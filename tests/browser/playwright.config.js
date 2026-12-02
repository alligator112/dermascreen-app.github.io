const { defineConfig } = require('@playwright/test');
const path = require('node:path');

const address = 'http://127.0.0.1:8765';
const root = path.resolve(__dirname, '../..');

module.exports = defineConfig({
  testDir: '.',
  timeout: 60_000,
  workers: 1,
  use: {
    baseURL: address,
    channel: process.env.DERMASCREEN_TEST_BROWSER || undefined
  },
  webServer: {
    command: 'python -m http.server 8765 --bind 127.0.0.1 --directory web',
    cwd: root,
    url: address
  }
});
