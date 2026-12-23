# Ruby Indoria licensing and attribution

Copyright (c) 2026 Abhishek "Abe" Indoria

This notice covers original work in Ruby Indoria owned by Abhishek "Abe" Indoria of Indoria Labs. Other authors retain their rights.

You may redistribute and modify the software covered by the [GNU Affero General Public License, version 3 only](LICENSE) under its terms. It comes without any warranty, including the implied warranties of merchantability and fitness for a particular purpose. The table below identifies the applicable terms for each component.

Ruby Indoria is a modified distribution of [Ruby](https://github.com/G0ldd1/ruby-gfx906) by G0ldd1 and contributors. On December 22, 2026, we adopted the [GNU Affero General Public License, version 3 only](LICENSE) (`AGPL-3.0-only`) for the combined distribution. Changes since [Ruby 2.2.1](https://github.com/G0ldd1/ruby-gfx906/tree/v2.2.1) include shared expert projections, pipelined weight loading, interruptible prompt processing, conversation archival and elastic context allocation.

## Which terms apply?

| Material | Terms |
|---|---|
| Ruby Indoria as a whole and new downstream code unless specified below | AGPL-3.0-only |
| Original Ruby code, including unchanged portions of modified files | [MIT](LICENSES/MIT.txt), Copyright (c) 2026 G0ldd1. Keep the complete notice. |
| Independently reusable GPU kernels in `src/kernels/`, the upload pipeline in `src/core/weight_upload.h` and changes explicitly contributed for upstream Ruby under MIT | [MIT](LICENSES/MIT.txt) with the applicable authors’ notices |
| Downstream scheduling, conversation residency, archival, elastic context and worker orchestration | AGPL-3.0-only for new downstream work |
| Standalone [Ruby Harness](harness/), inherited from Ruby | MIT |
| Vendored code, embedded notices and other third-party material | Their respective licenses. See [third-party code](third_party/README.md). |

This change leaves earlier MIT grants intact, including those covering [the previous main revision](https://github.com/AIndoria/ruby-indoria/tree/483b545748783095cea144d42580662203591ea7). A later change to a file does not erase the terms on the earlier code. Preserve the original copyright and permission notices with copies or substantial portions of MIT material.

## Reusing part of the engine

A file can contain both upstream Ruby and downstream changes. For example, `src/models/inkling-2-mini/inkling.hip` contains expert dispatch and paged history management. The [expert grouping submission](https://github.com/G0ldd1/ruby-gfx906/pull/77) gives an independently reusable implementation on the upstream base. To extract an MIT fix from a mixed file, use the MIT baseline and the separately identified MIT changes. Check that their dependencies are also available under compatible terms. See [contributing](CONTRIBUTING.md#licensing).

## Providing source

When distributing binaries or images, include these notices and the license texts. Supply the matching Corresponding Source under section 6, including the scripts needed to build and install that version. Keep the exact source revision and local modifications with each build.

Under section 13, a modified version that supports remote interaction must prominently offer its remote users the Corresponding Source of that version at no charge. For a hosted API, put a visible source link in the interface and API documentation available to those users. Point it at the exact deployed source, including local changes. A moving branch or a link to the upstream engine alone may describe different code.

The [source repository](https://github.com/AIndoria/ruby-indoria) contains the engine. Model weights and external runtime packages have their own terms.
