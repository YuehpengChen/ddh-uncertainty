// Loopback-only server for the browser integration test, on all three desktop OSes.
import {createServer} from 'node:http';
import {readFile} from 'node:fs/promises';
import {extname} from 'node:path';

const site = new URL('../demo/', import.meta.url);
const contentType = new Map(Object.entries({
  '.html':'text/html', '.mjs':'text/javascript', '.js':'text/javascript', '.wasm':'application/wasm',
  '.css':'text/css', '.png':'image/png', '.json':'application/json'
}));
createServer(async (request, response) => {
  try {
    const pathname = new URL(request.url, 'http://localhost').pathname;
    const target = new URL('.' + (pathname === '/' ? '/index.html' : pathname), site);
    if (!target.href.startsWith(site.href)) throw Error('Outside the test site');
    const bytes = await readFile(target);
    response.writeHead(200, {'Content-Type': contentType.get(extname(target.pathname)) || 'application/octet-stream'});
    response.end(bytes);
  } catch {
    response.writeHead(404);
    response.end();
  }
}).listen(8765, '127.0.0.1');
