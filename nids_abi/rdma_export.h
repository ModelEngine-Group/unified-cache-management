#ifndef RDMA_EXPORT_H
#define RDMA_EXPORT_H

#if defined(RDMA_SHARED BUILD)
    #define RDMA_API __attribute__((visibility("default")))
#else
    #define RDMA_API
#endif

#endif  // RDMA_EXPORT_H