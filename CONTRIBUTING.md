# Contributing

## Quality

Every kernel or numerics change must pass the KLD gate: decode-path KLD against a frozen llama.cpp reference on the
same GGUF. Report mean KLD before and after in the pull request.

- Build: `scripts/build.sh` (Docker, no ROCm on the host) or the native CMake line in the README.
- Reference, once per GGUF, with upstream llama.cpp:
  `llama-perplexity -m MODEL.gguf -f TEXT.txt -c 512 --chunks 4 -ub 1 --kl-divergence-base MODEL.kldbase`.
  Keep it and the text file: every later run compares against the same reference.
- Gate: `build/bin/g9-kld MODEL.gguf MODEL.kldbase` passes at mean KLD <= 0.01 and same top token >= 95 %.

Speed changes also need token identity: `g9-gen --check-n` (0 columns differ), MTP greedy output identical to
plain greedy, and a fresh process fed a prompt longer than one prefill chunk (over 1024 tokens) giving the same
greedy text with `--mtp 1` and `--mtp 0`. The first chunk of a cold process runs a different GEMM path from the
chunks after it, and a short prompt never reaches the second.

## Benchmarks

- Run only on an idle GPU (no other jobs, `gpu_busy_percent` under 10).
- Cool down 120 s, one warm-up run, then two measured runs. Report both.
- Compare against a same-day llama.cpp baseline on the same file and the same power cap.
- Report decode (tok/s), pp512 and pp8192, plus the power cap and clocks if prefill is power-bound.

## Commits

One change a commit, with the measured effect in the message.

## Licensing

You retain copyright in your original work. By contributing, you agree to the terms of the [component you change](NOTICE.md#which-terms-apply) and confirm that you have the right to contribute under those terms. No copyright assignment or separate CLA is required.

- Submit changes to the MIT components under MIT. This also applies to general fixes, kernel improvements and hardware support intended for submission to [upstream Ruby](https://github.com/G0ldd1/ruby-gfx906).
- Submit new downstream features under AGPL-3.0-only. I need your separate permission before I can offer your AGPL-only work to upstream Ruby under MIT.
- In mixed files, split the upstreamable change into a separate commit. Identify its SHA in the pull request and explicitly offer that change under MIT. Keep downstream dependencies out of that commit. Preserve existing license notices and record the source of borrowed code.

For a new file, mark the applicable license with an SPDX identifier. If a boundary is unclear, describe the affected portions in the pull request so I can clarify the terms before merging.
