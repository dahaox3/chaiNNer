# ComicReadScript image bridge

This fork adds two ordinary image nodes. In ComicReadScript, select the chaiNNer
upscale backend and configure the local URL and token. Translation remains a
separate service; translated pages can be fed through the same image workflow.

## Workflow

Connect `Receive Image → Upscale Image → Return Image`. Connect the receiver's
`Request ID` directly to the return node. Connect a model to Upscale Image as usual.
Receive Image needs a port (5004 by default), a random access token of at least
16 characters, a writable cache directory and a size limit in GiB (5 by default).
Zero disables disk caching. An image can pass through additional processing nodes.

Click Run once. The workflow keeps accepting images until Stop. Pause keeps the
listener open and queues requests. Stop while idle releases the listener promptly;
during inference, cancellation takes effect at the next cooperative checkpoint.
An inference or downstream node error stops the service and releases its resources.
Correct the workflow (for example, reduce tile size after an out-of-memory error)
and run it again. Restart after changing parameters or replacing model files.

Exactly one receiver, one return node and no other iterators are supported in a
service workflow. Ordinary finite batch workflows keep their existing behavior.
The service workflow occupies the main executor while serving.

## Same-subnet access

To share the workflow over a trusted LAN, set `CHAINNER_COMICREAD_LAN` to
the host's private IPv4 address and subnet prefix, such as `192.168.1.12/24`,
in the environment that starts chaiNNer. Run the same workflow. It opens a
second listener on that address and the Receive Image port. Allow that TCP
port through the host firewall for the selected interface and subnet.

Install [the LAN-capable userscript](https://raw.githubusercontent.com/dahaox3/ComicReadScript/chainner-upscale/ComicRead.user.js),
choose the chaiNNer backend and enter the host's LAN URL, such as
`http://192.168.1.12:5004`. Devices on that subnet can submit and fetch
jobs without configuring a token. The userscript manager must allow
`GM_xmlhttpRequest` to the LAN IP. Model settings, priority, deduplication
and results come from the same workflow and cache. The host still uses its
existing loopback URL and token for local access and clearing the disk cache.

## HTTP v1

The default listener binds to `127.0.0.1` and requires
`Authorization: Bearer <token>` for routes other than OPTIONS. The optional
LAN listener accepts clients from the configured subnet with its literal
IPv4 host in the request. Browser cross-origin access is limited to
extension origins. Clearing the cache requires the authenticated loopback
listener. Neither listener exposes the internal chaiNNer /run API.
The bridge never accepts filesystem paths, model paths or remote image URLs.

| Route | Request / response |
| --- | --- |
| `GET /v1/status` | Protocol version, workflow fingerprint, paused state and queue length |
| `POST /v1/jobs` | multipart `image`, unique `request_id` (20–80 URL-safe characters), optional numeric `priority` (0 highest). Returns `{id,state,cached,error,cache_ticket?}` |
| `GET /v1/jobs/{id}` | Job state. With `wait_while=queued` or `wait_while=processing`, waits up to two seconds for a state change when a wait slot is available. |
| `GET /v1/jobs/{id}/result` | PNG bytes; 409 until ready |
| `POST /v1/jobs/{id}/priority` | JSON `{priority: number}`; affects queued work |
| `DELETE /v1/jobs/{id}` | Cancels this subscriber, including uploads not yet received |
| `GET /v1/cache/{ticket}` | Cached PNG for the same original, or 404 if unavailable. Creates no subscription |
| `DELETE /v1/cache` | Clears managed PNG files when no queued or active work exists |

Responses are 200 on success; malformed uploads return 400, wrong tokens 401,
unknown/expired jobs 404, unavailable results or conflicts 409, excessive uploads
413, and a full queue 429. Bodies on failure are JSON `{error: string}`. Uploads
are limited to 64 MiB and decoded input to 40 million pixels. The queue holds up
to eight distinct images, with two slots reserved for priority 0 (visible pages).
Each new image reserves its queue position before decoding. Two uploads can
decode concurrently, including at most one preload. Matching content shares
decoding and inference across independent subscriber IDs. One
subscriber cancelling does not cancel another. An active GPU
operation is allowed to finish and populate the disk cache after cancellation.

New readers use a binary body when status advertises `binary_upload: true`.
POST the original image bytes as `application/octet-stream` to
`/v1/jobs?request_id=<id>&priority=<number>`. Both upload formats share the same
limits, deduplication and cache keys.

Ready jobs may include a random 32-character hexadecimal `cache_ticket` when
their result is in the disk cache. A reader can associate this ticket with the
same immutable source Blob for this workflow. Never reuse it based on URL alone.
The same listener access rules apply to ticket reads. The service keeps at most
2,048 tickets in memory, independent of job lifetime. On 404, resubmit the
original. Cache clear and service restart invalidate all tickets. A missing
ticket keeps the ordinary upload path available to older clients and servers.

When status advertises `wait_for_state: true`, LAN readers can wait for state
changes over HTTP. The service permits four concurrent state waits to leave slots
for uploads, results and cancellation. Legacy polling still works.

Completed subscriptions should be DELETEd after downloading. Abandoned jobs expire
after ten minutes. Under memory pressure the service temporarily spools
unclaimed PNGs in the configured cache directory, including with persistent
caching disabled. They remain available to all live subscribers through LRU
evictions and are released on cancellation, expiry, clear or shutdown. Retained
result memory is bounded, and the executor drains
preview tasks and caps stream timing history instead of accumulating them forever.

## Cache and maintenance

Cache keys combine uploaded bytes with a stable hash of the graph, literal inputs,
package execution settings and input-file paths, lengths and modification times.
The bridge implementation version is included. Increase `VERSION` in
`backend/src/chain/service.py` when inference/cache semantics change. Cache files
are SHA256-named PNGs, atomically written and evicted by last access. Clear only
removes owned files with this name pattern; unrelated files are preserved.

Keep `main` as the upstream mirror and merge it into `gfisrv2-support`. The bridge
is isolated from model implementations. The small generic execution extensions
are an opt-in `Generator.streaming` flag, a read-only
`NodeContext.execution_fingerprint` property, a default-off
`NodeContext.accepts_native_png` flag, optional streaming progress data,
and reliable cleanup after every execution exit. Existing node APIs default to
their previous behavior. `api.Aborted` and the executor now share one exception.
Service runs initialize the receiver once and reload static workflow inputs rather
than reusing GUI preview caches, so a changed model file or precision is respected.

Run `python -m pytest backend/tests/test_comicread.py -q`, normal backend tests,
Ruff and frontend type/lint checks after merging. Optional CUDA checkpoint tests
use `CHAINNER_GFISRV2_MODEL_DIR`; no weights are committed or downloaded by CI.
See the [reader fork](https://github.com/dahaox3/ComicReadScript/tree/chainner-upscale).
