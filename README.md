# ruby-indoria

ruby-indoria is an experimental downstream distribution of [Ruby for AMD gfx906](https://github.com/G0ldd1/ruby-gfx906) for concurrent, long-running inference. The work at Indoria Labs focuses on how an inference server can keep several conversations in memory, reuse computation and stay responsive while other clients read long documents.

**[AGPL-3.0-only](LICENSE)** · [MIT components and third-party notices](NOTICE.md) · [How to cite ruby-indoria](CITATION.cff)

## How changes reach a build

The diagram shows the relationship between the upstream project, the contribution fork and downstream builds. A change can ship downstream while its upstream review is still open.

```mermaid
flowchart TD
    U["Upstream Ruby · G0ldd1/ruby-gfx906"]
    F["Contribution fork · AIndoria/ruby-gfx906"]
    D["ruby-indoria · downstream integration"]
    P["Private experiments and engineering notes"]
    R["Public research · AIndoria/gfx906-research"]
    S["Inference servers and local installations"]

    U -->|Upstream releases| D
    U -->|Sync changes| F
    P -->|Experimental implementations| D
    D -->|Isolate reusable changes| F
    F -->|Pull requests| U
    D -->|Publish patches and measurements| R
    D -->|Versioned builds| S
```

Use the [contribution fork](https://github.com/AIndoria/ruby-gfx906) to follow patches proposed to upstream. The [public research archive](https://github.com/AIndoria/gfx906-research) records the hardware, software revisions, measurements and limitations behind individual experiments.

## Attribution

G0ldd1 and the Ruby contributors developed the upstream engine. Abhishek "Abe" Indoria ([ORCID](https://orcid.org/0009-0006-6523-4248)) directs the downstream research at Indoria Labs, with AI assistance in implementation, analysis and review.

Nequrim identified the multimodal prefix mismatch in [#54](https://github.com/G0ldd1/ruby-gfx906/issues/54). Ruby 2.2.1 includes the shared tokenization fix, Inkling logit comparisons and aberthondeleo’s Qwen optimizations. The [upstream README](README.upstream.md), full Git history and [original MIT license](LICENSES/MIT.txt) are preserved here.

When reporting a result, cite the downstream commit or release, the upstream base and the [research record](https://github.com/AIndoria/gfx906-research#research-index) for the experiment. See [providing source](NOTICE.md#providing-source) before distributing builds or hosting a modified server.

## Build from this checkout

The integration starts at [Ruby v2.2.1](https://github.com/G0ldd1/ruby-gfx906/tree/v2.2.1) (`fca6b04`). Use the [upstream prerequisites](docs/quickstart.md) and a ROCm toolchain targeting gfx906. Run these commands from the repository root.

```sh
cmake -S . -B build -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DRUBY_PORTABLE=ON -DCMAKE_HIP_ARCHITECTURES=gfx906
cmake --build build --target g9-server g9-inkbatch-test g9-resident g9-pool-lab
```

This is a local research build. There is no downstream release image. Upstream performance tables describe upstream builds.

## Try four workers on one report

The [resident services branch](https://github.com/AIndoria/ruby-indoria/tree/experimental/resident-services-221) adds an experimental HTTP interface for investigators that start with the same evidence. Switch to that branch before building the server. The [setup instructions](https://github.com/AIndoria/ruby-indoria/blob/experimental/resident-services-221/docs/indoria-context.md#shared-inkling-workers) and [Python example](https://github.com/AIndoria/ruby-indoria/blob/experimental/resident-services-221/examples/shared_workers.py) show how one authenticated client can prepare a report, fork four private assignments, collect answers and retire the handles.

On an MI60, each worker reused 1,043 prompt tokens. Four full pages stayed shared, with the last 19 tokens copied into each private tail. All four workers found their assigned code words after the parent retired. This short, synthetic example tests ownership and reuse. It grants no tool permissions.

That branch also supports archiving ordinary paged Inkling histories and letting a Qwen reader finish before moving its cache. The table below describes `main`. For kernel experiments, see [expert grouping against upstream](https://github.com/G0ldd1/ruby-gfx906/pull/77) and [five through eight writers](https://github.com/AIndoria/ruby-indoria/tree/experimental/odd-columns-221).

## What the experiments change

| Scope | Selection | Effect |
|---|---|---|
| Model loading | `G9_WEIGHT_UPLOAD=original` (default), `bounded`, `pageable` or `pipeline` | Compare one full pin, one 8 MiB window, 32 KiB pageable copies and two alternating 8 MiB windows. `G9_LOAD_TIMING=1` prints the actual pin count and timings. |
| Inkling decode | `G9_INK_GROUP_MASK=3` | Group matching routed experts on the device for both projections. Two writers use pairs. Larger batches use up to four inputs per tile. Force a width with `G9_INK_GROUP=2` or `4`. |
| Inkling representation | `G9_INK_NV4=1` | Recode supported expert weights at load time. The GGUF stays unchanged. |
| Inkling history | `G9_INK_POOL_PAGES=1792` | Share a budget of 458,752 full-attention positions between resident requests in 256-token units. `--ctx` still caps each request. |
| Inkling scheduling | `G9_INK_WRITERS=4` with seven slots | Rotate up to four eligible writers while keeping seven histories resident. Quick edits and checkpoint trimming have independent switches, `G9_INK_QUICK_EDIT=1` and `G9_INK_TRIM=1`. |
| Qwen4 history | `G9_QWEN_POOL=1` with `--ctx 262144 --slots 2 --mtp 2 --kv q8_0` | Interpret context as a combined budget. The server reserves room for generation before moving the boundary. No host archive, static split or detached reader in this mode. |

The two bounded loaders can fall back to pageable uploads on pin exhaustion. The pipeline overlaps packing with copies for eligible matrices. Large unsupported layouts may still require a full pageable scratch buffer. These switches govern the model upload path. Other allocations in HIP or the engine have independent policies.

### How to read the capacity numbers

If one Qwen request reserves 163,840 positions, 98,304 remain for the other. Increasing the first reservation can move live rows of the second request. Its logical positions and model weights stay put. A conflicting live reservation can produce HTTP 409. Clients should wait or shorten their input before retrying.

Inkling can instead add a page without moving neighboring histories. A common capacity budget alone does **not** imply that two HTTP requests share document contents. The standalone residency experiment can reference immutable prefix pages across model states. Private tails, sampling, recurrent state and any client permissions remain separate. See [context layout and worker design](docs/indoria-context.md).
