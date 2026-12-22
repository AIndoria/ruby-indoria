#pragma once
#include <algorithm>

// The caller has checked the live histories and requested reservations.
// All three coordinates are multiples of k. No need to move a valid split.
namespace qwen_rows {
constexpr int k=1024;
enum class Placement { nearest, midpoint, far, step16, recent };
// An empty history has lo>hi. Forget the history only when no split
// satisfies both it and today's request. Never modify admission bounds.
struct Recent { int lo=1, hi=0; };
inline int place(int old, int low, int high, Placement policy, Recent& recent) {
    if (policy==Placement::recent) {
        if (recent.lo<=recent.hi && low<=recent.hi && high>=recent.lo) {
            low=std::max(low,recent.lo);
            high=std::min(high,recent.hi);
        }
        recent={low,high};
    }
    if (old>=low && old<=high) return old;
    const bool right=old<low;
    switch (policy) {
    case Placement::recent:
    case Placement::midpoint: {
        const int n=(high-low)/k;
        return right ? high-(n/2)*k : low+(n/2)*k;
    }
    case Placement::far:
        return right ? high : low;
    case Placement::step16:
        return std::clamp(old+(right ? 16 : -16)*k,low,high);
    default:
        return std::clamp(old,low,high);
    }
}
} // namespace qwen_rows
