#pragma once
#include <cstdint>
#include <cstddef>

#ifdef __HIPCC__
#define INK_HD __host__ __device__
#else
#define INK_HD
#endif
namespace resident {
using Page = uint32_t;
// One virtual page covers the same 256 positions in the 8 full visits,
// each with independent K and V planes. Ring and convolution state stay private.
// A device launch binds a table per physical state, not per decode column.
struct Layout {
    static constexpr unsigned rows=256, heads=8, width=128, scales=8;
    static constexpr size_t plane_bytes=heads*rows*(width+scales);
    static constexpr size_t page_bytes=16*plane_bytes;
    struct Row { size_t code, scale; };
    INK_HD static Row at(Page page, unsigned plane, unsigned head, unsigned pos) {
        const size_t base=size_t(page)*page_bytes+plane*plane_bytes;
        const size_t i=head*rows+pos%rows;
        return {base+i*width,base+heads*rows*width+i*scales};
    }
    INK_HD static Row lookup(const Page *table, unsigned plane, unsigned head, unsigned pos) {
        return at(table[pos/rows],plane,head,pos);
    }
};
}
#undef INK_HD
