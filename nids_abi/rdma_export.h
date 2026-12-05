#ifndef RDMA_EXPORT_H
#define RDMA_EXPORT_H

/* Builds that export this ABI from a shared library define RDMA_SHARED_BUILD.
 * The original condition spelled a two-token macro name, which is not valid
 * preprocessor syntax and failed to compile; dlopen consumers only need the
 * empty expansion below. */
#if defined(RDMA_SHARED_BUILD)
    #define RDMA_API __attribute__((visibility("default")))
#else
    #define RDMA_API
#endif

#endif  // RDMA_EXPORT_H
