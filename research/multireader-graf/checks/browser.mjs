/** Run with `node browser.mjs <demo URL> [chromium|firefox|webkit]` after installing Playwright. */
import assert from 'node:assert/strict';
import {chromium, firefox, webkit} from 'playwright';

const [address, engine = 'chromium'] = process.argv.slice(2);
const launchers = {chromium, firefox, webkit};
assert.ok(address && Object.hasOwn(launchers, engine), 'Expected a demo URL and optional browser engine');
const origin = new URL(address).origin;
const browser = await launchers[engine].launch({executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH});
const context = await browser.newContext({serviceWorkers: 'block'});
const requests = [];
const issues = [];
context.on('request', request => {
  const url = new URL(request.url());
  if (url.protocol === 'blob:' || url.protocol === 'data:') return;
  requests.push({method: request.method(), url: url.href});
  if (url.origin !== origin || !['GET', 'HEAD'].includes(request.method()) || url.search || request.postDataBuffer()) {
    issues.push(`Unexpected request ${request.method()} ${url.origin}${url.pathname}`);
  }
});

// Independent PyTorch reference endpoints in degrees. The fourth input is a crop
// of the first PNG generated at test time; the webpage never receives these values.
const intervals = {
  'hip-01': [62.892062, 73.732512],
  'hip-02': [46.435647, 68.864323],
  'hip-03': [48.964934, 65.501994],
  'cropped file': [59.559825, 70.213463],
};

async function runAndCheck(page, name) {
  await page.locator('#run').click();
  // On failure the app also re-enables Run. Surface its error without waiting for a chart.
  await page.waitForFunction(() => !document.getElementById('run').disabled, null, {timeout: 120_000});
  assert.equal(await page.locator('#status').innerText(), 'Prediction completed on this device.', name);
  assert.equal(await page.locator('#drawings tr').count(), 5, `${name}: five draws`);
  const summary = await page.locator('#summary').innerText();
  const match = /interval\s+([\d.]+)°\s+to\s+([\d.]+)°/i.exec(summary);
  assert.ok(match, `${name}: missing interval: ${summary}`);
  const measured = match.slice(1, 3).map(Number);
  measured.forEach((value, i) => {
    assert.ok(Math.abs(value - intervals[name][i]) < 0.02, `${name}: endpoint ${value} differs from ${intervals[name][i]}`);
  });
  await page.locator('input[name="drawing"][value="all"]').check();
  assert.equal(await page.locator('#scan g[data-drawing]').count(), 5, `${name}: five overlays`);
  assert.equal(await page.locator('#scan g[data-drawing] circle').count(), 25, `${name}: five landmarks in each overlay`);
  console.log(`${engine}: ${name}: ${measured.join('–')} degrees`);
}

async function assertNoUserState(page) {
  assert.equal(await page.locator('#drawings tr').count(), 0);
  assert.equal(await page.locator('#summary').textContent(), '');
  assert.equal(await page.locator('#file').inputValue(), '');
  assert.equal(await page.locator('#scan image[href^="blob:"], #scan image[href^="data:"]').count(), 0);
  const storage = await page.evaluate(async () => ({
    local: localStorage.length,
    session: sessionStorage.length,
    databases: typeof indexedDB.databases === 'function' ? (await indexedDB.databases()).length : 0,
    caches: typeof caches === 'undefined' ? 0 : (await caches.keys()).length,
  }));
  assert.deepEqual(storage, {local: 0, session: 0, databases: 0, caches: 0});
}

try {
  const page = await context.newPage();
  const pageErrors = [];
  page.on('pageerror', e => pageErrors.push(e.message));
  await page.goto(address, {waitUntil: 'load'});
  for (const name of ['hip-01', 'hip-02', 'hip-03']) {
    await page.locator('#example').selectOption(name);
    await runAndCheck(page, name);
  }

  // Produce the same 241 × 212 crop as the Python reference with native pixels.
  const base64 = await page.evaluate(async () => {
    const image = new Image();
    image.src = new URL('cases/hip-01.png', document.baseURI).href;
    await image.decode();
    const canvas = document.createElement('canvas');
    canvas.width = 241;
    canvas.height = 212;
    canvas.getContext('2d').drawImage(image, 15, 5, 241, 212, 0, 0, 241, 212);
    return canvas.toDataURL('image/png').split(',')[1];
  });
  const beforeUpload = requests.length;
  const knownAssets = new Set(requests.map(request => request.url));
  await page.locator('#example').selectOption('upload');
  await page.locator('#file').setInputFiles({name: 'local-crop.png', mimeType: 'image/png', buffer: Buffer.from(base64, 'base64')});
  await page.waitForFunction(() => document.getElementById('status').textContent === 'Image ready.');
  // No new destinations or arbitrary GET requests are necessary for a visitor's image.
  // Only the same static assets downloaded for the public examples may be requested.
  await runAndCheck(page, 'cropped file');
  for (const request of requests.slice(beforeUpload)) {
    assert.ok(knownAssets.has(request.url), `Unexpected asset during local-file inference: ${request.url}`);
  }
  const image = page.locator('#scan image');
  assert.equal(await image.getAttribute('width'), '241');
  assert.equal(await image.getAttribute('height'), '212');
  await page.locator('#clear').click();
  await assertNoUserState(page);
  assert.equal(await page.locator('#scan image').count(), 0);
  assert.ok(await page.locator('#run').isDisabled());
  await page.close();

  const fresh = await context.newPage();
  await fresh.goto(address, {waitUntil: 'load'});
  await assertNoUserState(fresh);
  assert.notEqual(await fresh.locator('#example').inputValue(), 'upload');
  // A fresh tab may display the public default example. No user-supplied image may return.
  for (const href of await fresh.locator('#scan image').evaluateAll(nodes => nodes.map(n => n.getAttribute('href')))) {
    assert.match(href, /(?:^|\/)cases\/hip-0[123]\.png$/);
  }
  assert.deepEqual(await context.cookies(), []);
  assert.deepEqual(issues, []);
  assert.deepEqual(pageErrors, []);
  console.log(`${engine}: four live predictions, no upload requests, Clear and fresh-tab checks passed`);
} finally {
  await browser.close();
}
