# ruby-indoria

I wanted to keep seven conversations open on one MI60. Most of the time only a few of them are generating anything. Why should the seventh have to read its entire history again just because the other six got a turn?

This is my fork of [G0ldd1's Ruby](https://github.com/G0ldd1/ruby-gfx906), an inference engine for AMD gfx906 cards. With Inkling 2 Mini I can keep all seven conversations in VRAM and let up to four write at a time. With Qwen4 two chats can split the same block of memory unevenly and move the boundary as they grow.

I keep [the measurements](https://github.com/AIndoria/gfx906-research) separately, including the time I [tried growing the second conversation backwards](https://github.com/AIndoria/gfx906-research/tree/main/experiments/GFX-006).

## Build from this checkout

`main` starts from [Ruby 2.2.1](https://github.com/G0ldd1/ruby-gfx906/tree/v2.2.1) (`fca6b04`). You'll need CMake 3.21 or newer, Ninja and a ROCm toolchain with gfx906 support. The Docker image in the [upstream quickstart](docs/quickstart.md) runs upstream Ruby. To try these changes, build from the root of this checkout.

```sh
cmake -S . -B build -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DRUBY_PORTABLE=ON -DCMAKE_HIP_ARCHITECTURES=gfx906
cmake --build build --target g9-server g9-inkbatch-test g9-resident g9-pool-lab
```

### Seven Inkling conversations, four writers

Set `MODEL` to the path of your Inkling 2 Mini GGUF. Here's a configuration for a single card with enough VRAM for the model, the page pool and seven sets of working state.

```sh
G9_INK_POOL_PAGES=1792 G9_INK_WRITERS=4 G9_INK_MS=250 \
  build/bin/g9-server "$MODEL" --host 127.0.0.1 --slots 7 --ctx 98304 --kv q8_0
```

The seven chats share **458,752 tokens** of space in 256-token pages. Each chat can use up to 98,304. A short chat leaves more room for the rest, and each keeps its own history.

`G9_INK_MS=250` lets Ruby pause a long prompt to keep other replies moving. On `main`, pick either paged histories or a host archive. [The experimental branch](https://github.com/AIndoria/ruby-indoria/tree/experimental/resident-services-221) supports both together.

### Two Qwen4 conversations

For Qwen4, set `MODEL` to the Qwen4 GGUF and run this server on its own.

```sh
G9_QWEN_POOL=1 build/bin/g9-server "$MODEL" --host 127.0.0.1 \
  --ctx 262144 --slots 2 --mtp 2 --kv q8_0
```

Ruby splits **262,144 cache positions** between the two chats. If you paste a book into one and ask a short question in the other, the book can take up most of the space. Ruby leaves room for both replies. If you get HTTP 409 or see `context_pool_full` in a stream, try a shorter prompt or lower `max_tokens`.

This mode uses one card and a model with MTP support. Leave the host archive, static split and detached reader off. [How the cache moves](docs/indoria-context.md)

## Try four workers on one report

What if four requests actually *do* start with the same document? In [this example](https://github.com/AIndoria/ruby-indoria/blob/experimental/resident-services-221/examples/shared_workers.py) the report contains four code words. Each worker has to find the one for its station.

On my MI60 all four got their word right. Each reused 1,043 prompt tokens, even after I retired the parent. The workers shared four complete pages and each got its own copy of the last 19 tokens.

The HTTP interface for this example lives on [experimental/resident-services-221](https://github.com/AIndoria/ruby-indoria/tree/experimental/resident-services-221). Switch to that branch **before building** and follow the [worker setup](https://github.com/AIndoria/ruby-indoria/blob/experimental/resident-services-221/docs/indoria-context.md#shared-inkling-workers). It's designed for one trusted client on localhost. The workers answer questions without running tools. That branch also lets a Qwen reader finish before moving its cache.

## Other experiments on main

| What to try | Settings |
|---|---|
| Load weights without pinning the whole buffer | `G9_WEIGHT_UPLOAD=original` (default) pins once. `bounded` uses one 8 MiB window, `pageable` copies 32 KiB at a time and `pipeline` alternates two 8 MiB windows. Set `G9_LOAD_TIMING=1` to print timings and pin counts. |
| Reuse expert weights across Inkling writers | `G9_INK_GROUP_MASK=3` groups matching experts for both projections. Two writers pair up. Larger batches use up to four inputs per tile. Force a width with `G9_INK_GROUP=2` or `4`. |
| Recode supported Inkling experts during loading | `G9_INK_NV4=1` leaves the GGUF on disk alone. |
| Speed up short text edits | Add `G9_INK_QUICK_EDIT=1` to the seven-chat example. When Ruby can reuse the start of a text prompt and has at most 512 tokens left to read, it gets back to the edit after one batch of replies. |

Both windowed loaders can fall back to pageable uploads if pinning fails. The pipeline overlaps packing and copying where it can. Some layouts still need a full scratch buffer. These options only affect weight uploads.

See [the expert grouping patch in Ruby](https://github.com/G0ldd1/ruby-gfx906/pull/77) and the separate [five to eight writer experiments](https://github.com/AIndoria/ruby-indoria/tree/experimental/odd-columns-221).

<details>
<summary>How changes get back to Ruby</summary>

I try changes here, publish [measurements and patches](https://github.com/AIndoria/gfx906-research) and send individual fixes upstream from [my contribution fork](https://github.com/AIndoria/ruby-gfx906).

![Upstream releases and private experiments feed ruby-indoria. Reusable changes go back through the contribution fork. Local servers run the builds.](docs/ruby-indoria.svg)

</details>

## Credits

I’m [Abe](https://github.com/AIndoria). I maintain this fork and run it on my MI60s. Thanks to [G0ldd1](https://github.com/G0ldd1/ruby-gfx906), who created and maintains [Ruby](README.upstream.md), and to [everyone who contributes to the engine](https://github.com/G0ldd1/ruby-gfx906/graphs/contributors).

I used three AI assistants on this fork. Astra (OpenAI Codex) helped me write, test and profile the code. Lyra reviewed results and suggested experiments, and Ava helped me write the documentation.

[AGPL-3.0-only](LICENSE) · [MIT components and other licenses](NOTICE.md) · [Providing source](NOTICE.md#providing-source) · [Citation](CITATION.cff)
