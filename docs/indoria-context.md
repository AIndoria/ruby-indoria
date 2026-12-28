# Who owns a context?

I wanted to be able to paste a book into one chat without having to guess how much space I’d need for the other one. If I split the cache down the middle, the first chat can run out of room while the other half of the cache sits practically empty.

Then there’s the case where I want to ask two different questions about the same book. Can Ruby keep just one copy? That depends on what came *before* the book, right down to the token IDs.

## Two ways to grow a Qwen conversation

Say I start with 262,144 cache positions, half for each chat. Chat A has 81,920 tokens and B has 40,000. If Ruby needs to reserve 163,840 positions for A, it can slide B over by 32,768 rows. With that split, B starts at physical row 163,840 and still has 98,304 positions.

In the [server implementation](../src/models/qwen3.8-27b/qwen35.hip), A never moves. The engine waits for a safe boundary and copies only B’s occupied K, V, raw index rows and completed pooled keys. On a right shift the high end moves first. Each copy is no longer than the displacement so the source and destination never overlap within a single transfer. A tiny shift can require many transfers. The logical positions do not change. The scheduler checks both live histories, promised responses and headroom before moving anything. The placement rule can leave additional slack.

If an OpenAI chat request won’t fit alongside the other conversation, the server returns HTTP 409 with type `context_pool_full`. A stream has already sent its headers, so look for the same error in an SSE event before `[DONE]`.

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

This is the interface I had in mind. You can try the [Inkling worker example](../README.md#try-four-workers-on-one-report) on the experimental branch.

1. **Prepare** a common system prompt, inert tool descriptions and evidence. Save a checkpoint at a committed position. Return an opaque handle scoped to the client and a monotonically increasing revision. Include whether a sampled token remains to be consumed.
2. **Fork** at that exact handle and revision. Supply a private assignment, seed, token budget and priority. Check the total capacity before publishing any child. If it is unavailable, wait, do the work sequentially or choose a smaller budget.
3. **Collect** results with assignment ID, revision and references into the evidence. Reject late or cancelled results even if the text has reverted to an earlier version. Reconcile contradictory claims before releasing a conclusion. Ask for missing evidence if needed.
4. **Retire** logical handles immediately on cancellation. Release pages only after the last reader and outstanding device operation finish. Reusing a writer slot must never silently give a stale handle access to its next occupant.

Forking a conversation copies model state. It doesn't copy credentials. If a worker suggests a tool call, the orchestrator still has to check it against that worker’s current assignment and permissions.
