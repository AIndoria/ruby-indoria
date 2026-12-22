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

## A proposed worker interface

These are design notes for a client. No worker endpoint is exposed by this build.

1. **Prepare** a common system prompt, inert tool descriptions and evidence. Save a checkpoint at a committed position. Return an opaque handle scoped to the client and a monotonically increasing revision. Include whether a sampled token remains to be consumed.
2. **Fork** at that exact handle and revision. Supply a private assignment, seed, token budget and priority. Check the total capacity before publishing any child. If it is unavailable, wait, do the work sequentially or choose a smaller budget.
3. **Collect** results with assignment ID, revision and references into the evidence. Reject late or cancelled results even if the text has reverted to an earlier version. Reconcile contradictory claims before releasing a conclusion. Ask for missing evidence if needed.
4. **Retire** logical handles immediately on cancellation. Release pages only after the last reader and outstanding device operation finish. Reusing a writer slot must never silently give a stale handle access to its next occupant.

A worker receives no credentials or execution authority from its checkpoint. The orchestrator authenticates each request for action independently against the current assignment and permissions. A tool suggestion is data until that check succeeds.
