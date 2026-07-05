#pragma once

#include <algorithm>
#include <cstdint>

namespace tl {

struct SumOp {
  template <typename T> static T apply(T x, T y) { return x + y; }
};
struct MaxOp {
  template <typename T> static T apply(T x, T y) { return x > y ? x : y; }
};
struct MinOp {
  template <typename T> static T apply(T x, T y) { return x < y ? x : y; }
};
struct BitAndOp {
  template <typename T> static T apply(T x, T y) { return x & y; }
};
struct BitOrOp {
  template <typename T> static T apply(T x, T y) { return x | y; }
};
struct BitXorOp {
  template <typename T> static T apply(T x, T y) { return x ^ y; }
};

// CPU AllReduce: serial tree reduction used when cross-thread reduction is
// required.  With CPU fragment layouts (replicate=1) the ReduceLowerer usually
// emits pure serial loops and never calls these entry points.
template <typename Reducer, int threads, int scale, typename ThreadOffsetT,
          int batch = 1, int workspace_stride = 0>
struct AllReduce {
  template <typename T> static void run(T *ptr) {
    if (threads <= 1) {
      return;
    }
    T acc = *ptr;
    for (int t = 1; t < threads; ++t) {
      acc = Reducer::apply(acc, ptr[t * scale]);
    }
    *ptr = acc;
  }

  template <typename T> static void run_batch(T *ptr) {
    for (int b = 0; b < batch; ++b) {
      T *elem = ptr + b * workspace_stride;
      run(elem);
    }
  }
};

} // namespace tl
