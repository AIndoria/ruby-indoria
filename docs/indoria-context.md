# Who owns a context?

An execution slot holds the current computation. A context reservation says how much history the request is allowed to use. Sharing a physical page makes a third, stronger promise. Every reader must agree on exactly what produced those bytes.

## Two ways to grow a Qwen conversation

Consider two live histories. A has 81,920 tokens and B has 40,000. They start with 131,072 positions each. A asks to reserve 163,840 positions in total. With nearest placement the boundary moves right by 32,768. B now begins at physical row 163,840 and has 98,304 positions available.

In the [server implementation](../src/models/qwen3.8-27b/qwen35.hip), A never moves. The engine waits for a safe boundary and copies only B’s occupied K, V, raw index rows and completed pooled keys. On a right shift the high end moves first. Each copy is no longer than the displacement so the source and destination never overlap within a single transfer. A tiny shift can require many transfers. The logical positions do not change. The scheduler checks both live histories, promised responses and headroom before moving anything. The placement rule can leave additional slack.

For an OpenAI chat request that cannot fit alongside a retained conversation, a whole response reports HTTP 409 with type `context_pool_full`. A stream has already sent headers. It reports the same type and code inside an SSE error event, then sends `[DONE]`. Check for an error before accepting a result.

The [alternative GPU experiment](../experiments/qwen-pages/rows.hip) keeps 1,024 tokens per page. B takes page 255, then page 254 and so on. The first 1,024 rows still run forward. B’s logical rows 1,023 and 1,024 land at physical rows 262,143 and 260,096 respectively. A single contiguous 2-row read there would cross the allocation boundary. Every path operating on a range must split at page boundaries or translate the row first.

```sh
hipcc -std=c++17 --offload-arch=gfx906 -O3 experiments/qwen-pages/rows.hip -o rows
# Run with one idle gfx906 device visible to HIP
./rows
```

Layout 0 is linear, 1 descends by page and 2 aliases a low immutable prefix with descending private pages. Output fields after `layout` are pass, layout, rows per page, 32-bit words per row, rows, prefix length, traversal step and microseconds per scan. Each K or V row uses 544 bytes. Each raw index row uses 256 bytes. A pooled index page holds 256 completed groups of four. The test copies the partial page and poisons the parent's private tail in the synthetic shared case. It checks the predicted row contents and every scan result. Its two access patterns are sequential and a fixed permutation. This measures address translation and scans. No attention scores, MTP or language model run in this experiment.

## What a shared prefix requires

A branch may share completed pages only under the same weights, adapters, runtime layout, positional scheme, effective token prefix and multimodal input identities. An identical document after two different instructions fails that test. At a fork after 32,779 rows the first 32 pages can be immutable. The next 11 rows and the unfinished four-row index group belong to each continuation. Preserve recurrent state, checkpoint positions, sampling state, pending tokens and MTP draft state per branch. Recompute invalid partial groups after a rewind. A write to a shared page needs a private copy.

The current two-slot Qwen server uses movable, contiguous histories. The separate Inkling experiments use 256-token pages with independent ownership. Neither server can consume another model’s KV cache.

### A loan to a Qwen reader

The optional detached reader borrows a slot’s existing buffers. While it works, a request fitting in the other slot’s current reservation may start. A resize waits until the reader synchronizes its stream and the scheduler takes the view back. At that point the engine recomputes the required live rows before moving the split. If the extra reader would not fit, Ruby falls back to reading in turns. `G9_OVERLAP=0` forces that control.

## Shared Inkling workers

The opt-in endpoint serves a **single trusted orchestrator** on a dedicated server. It supports text evidence and greedy assignments. The server-wide key authenticates one shared trust domain. Keep it on a private loopback listener. No endpoint runs tools or passes credentials to a model.

Set `MODEL` to an Inkling 2 Mini GGUF and `RUBY_KEY_FILE` to a private file containing a random API key. Export the latter in the client shell too.

```sh
G9_INK_WORKERS=1 G9_INK_POOL_PAGES=128 G9_INK_MS=250 \
  build/bin/g9-server "$MODEL" --host 127.0.0.1 --port 8080 \
    --api-key-file "$RUBY_KEY_FILE" --ctx 8192 --slots 5 --kv q8_0 --edit-checkpoint
# In a second shell
python3 examples/shared_workers.py
```

[The example](../examples/shared_workers.py) assigns one station to each of four workers and prints their answers. Every call is a JSON POST under `/experimental/workers/` with `X-API-Key` or bearer authentication. The feature is disabled by default.

| Route | Body fields | Result |
|---|---|---|
| `prepare` | `evidence` | A 202 ticket with opaque `handle` and monotonic `revision`. Poll collect until prepared. |
| `fork` | Parent ticket, `task`, optional `max_tokens` | A new 202 ticket. A queued fork can still fail if the parent retires or capacity runs out. |
| `collect` | Ticket | 202 while pending. On success 200 with prefix size or final content, finish reason, reused tokens and shared page count. An unknown, obsolete or failed ticket returns 409. |
| `retire` | Ticket | Invalidate the ticket and signal cancellation. Storage is reclaimed later on the engine thread. |

The server renders evidence followed by an assignment delimiter. Preparation stops at a common token boundary before sampling. A fork checks all rendered prefix IDs and clones private recurrent and sliding state. Full 256-token pages are immutable, and the unfinished page is copied. An aligned prefix is shortened by one token so the root always retains a private page. Additional reply capacity is reserved before linking a child. Releasing a root leaves already cloned children intact. A queued child still waiting for the parent can be refused. The client decides which revisions to use.

Results remain in memory until retired. Use a finally block to retire every ticket, including failed jobs. The prototype caps the registry at 32 tickets, reserves at least one runnable slot and accepts forks only from prepared roots. Replacing evidence requires a new prepare. The client must explicitly cancel any obsolete children. Handle lifetime ends at process exit. There is no cross-tenant isolation or automatic ticket expiry.

### Host archival

With q8 KV, `--edit-checkpoint` and `--chat-resume MB`, ordinary private paged conversations can be displaced. The archive stores used rows in logical page order, with offsets for each head’s codes and scales. This allows an earlier cut to end inside a formerly complete page. A restore resolves today’s physical addresses. Root handles and worker outputs remain outside the ordinary archive. A pinned root consumes a physical slot, and starting a worker can displace an idle cached conversation. Budget for CPU memory separately.
