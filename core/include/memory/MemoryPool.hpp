#pragma once

#include <mutex>
#include <vector>

#include <include/base/ScalarType.hpp>
#include <include/base/DeviceType.hpp>


namespace ndpp
{

namespace ndpp_memory
{

/*
    MemoryPool: Numeric memory pool via same ndpp::ndpp_memory::DeviceType.
    P.S Initialized via MemoryPool(const DeviceType), and it must inherit this class via public to different device(memory) type.
*/   
class MemoryPool 
{
private:
    struct Block 
    {
        void *ptr = nullptr;
        int64_t capacity = 0;
        ScalarType scalar_t;
    };

    DeviceType _device_t;
    std::vector<Block> free_blocks_;
    mutable std::mutex mutex_;

public:
    MemoryPool(const DeviceType device_t);

    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    ~MemoryPool();

    // Destory all pointers in pool.
    void destory(const string &file_name, const string &method_name);

    // Assigns the poiner from the pool.
    void* assign(const int64_t capacity, const ScalarType scalar_t,
                 const string &file_name, const string &method_name);
    
    // Recycles the poiner to the pool.
    void recyle(void *ptr, const int64_t capacity, const ScalarType scalar_t,
                const string &file_name, const string &method_name);
};


// HostMemoryPool: Numeric memory pool in host.
class HostMemoryPool : public MemoryPool
{
public:
    inline HostMemoryPool() : MemoryPool(DeviceType::Host) {}
};
inline HostMemoryPool& getHostMPool() 
{
    static HostMemoryPool h_mpool;
    return h_mpool;
}

#ifdef CUDA

// CudaDeviceMemoryPool: Numeric memory pool in cuda device.
class CudaDeviceMemoryPool : public MemoryPool
{
public:
    inline CudaDeviceMemoryPool() : MemoryPool(DeviceType::CudaDevice) {}
};
inline CudaDeviceMemoryPool& getCuDeviceMPool() 
{
    static CudaDeviceMemoryPool cudev_mpool;
    return cudev_mpool;
}

// CudaPinnedMemoryPool: Numeric memory pool in cuda pinned.
class CudaPinnedMemoryPool : public MemoryPool
{
public:
    inline CudaPinnedMemoryPool() : MemoryPool(DeviceType::CudaPinned) {}
};
inline CudaPinnedMemoryPool& getCuPinnedMPool() 
{
    static CudaPinnedMemoryPool cupin_mpool;
    return cupin_mpool;
}

// CudaUnifiedMemoryPool: Numeric memory pool in cuda unified.
class CudaUnifiedMemoryPool : public MemoryPool
{
public:
    inline CudaUnifiedMemoryPool() : MemoryPool(DeviceType::CudaUnified) {}
};
inline CudaUnifiedMemoryPool& getCuUnifiedMPool() 
{
    static CudaUnifiedMemoryPool cuunif_mpool;
    return cuunif_mpool;
}

// CudaZeroCpyMemoryPool: Numeric memory pool in cuda zero-copy.
class CudaZeroCpyMemoryPool : public MemoryPool
{
public:
    inline CudaZeroCpyMemoryPool() : MemoryPool(DeviceType::CudaZeroCpy) {}
};
inline CudaZeroCpyMemoryPool& getCuZeroCpyMPool() 
{
    static CudaZeroCpyMemoryPool cuzcpy_mpool;
    return cuzcpy_mpool;
}

#endif


// mixScalarAllocPooled: Scalar memory allocation by memory pool handler.
inline void* mixScalarAllocPooled(const int64_t capacity, const ScalarType scalar_t, const DeviceType device_t,
                                  const string &file_name, const string &method_name)
{
    switch (device_t)
    {
        case DeviceType::Host:
            {
                HostMemoryPool& h_mpool = getHostMPool();
                return h_mpool.assign(capacity, scalar_t, file_name, method_name);
            }
    #ifdef CUDA
        case DeviceType::CudaDevice:
            {
                CudaDeviceMemoryPool& cudev_mpool = getCuDeviceMPool();
                return cudev_mpool.assign(capacity, scalar_t, file_name, method_name);
            }
        case DeviceType::CudaPinned:
            {
                CudaPinnedMemoryPool& cupin_mpool = getCuPinnedMPool();
                return cupin_mpool.assign(capacity, scalar_t, file_name, method_name);
            }
        case DeviceType::CudaUnified:
            {
                CudaUnifiedMemoryPool& cuunif_mpool = getCuUnifiedMPool();
                return cuunif_mpool.assign(capacity, scalar_t, file_name, method_name);
            }
        case DeviceType::CudaZeroCpy:
            {
                CudaZeroCpyMemoryPool& cuzcpy_mpool = getCuZeroCpyMPool();
                return cuzcpy_mpool.assign(capacity, scalar_t, file_name, method_name);
            }
    #endif
    }

    return nullptr;
}


// mixScalarDeAllocPooled: Scalar memory deallocation by memory pool handler.
inline void mixScalarDeAllocPooled(const DeviceType device_t, const string &file_name, const string &method_name)
{
    switch (device_t)
    {
        case DeviceType::Host:
            {
                HostMemoryPool& h_mpool = getHostMPool();
                h_mpool.destory(file_name, method_name);
                break;
            }
    #ifdef CUDA
        case DeviceType::CudaDevice:
            {
                CudaDeviceMemoryPool& cudev_mpool = getCuDeviceMPool();
                cudev_mpool.destory(file_name, method_name);
                break;
            }
        case DeviceType::CudaPinned:
            {
                CudaPinnedMemoryPool& cupin_mpool = getCuPinnedMPool();
                cupin_mpool.destory(file_name, method_name);
                break;
            }
        case DeviceType::CudaUnified:
            {
                CudaUnifiedMemoryPool& cuunif_mpool = getCuUnifiedMPool();
                cuunif_mpool.destory(file_name, method_name);
                break;
            }
        case DeviceType::CudaZeroCpy:
            {
                CudaZeroCpyMemoryPool& cuzcpy_mpool = getCuZeroCpyMPool();
                cuzcpy_mpool.destory(file_name, method_name);
                break;
            }
    #endif
    }
}


// mixScalarRecyclePooled: Scalar memory recycling by memory pool handler.
// P.S It's not really deallocation, just returns to memory pool.
inline void mixScalarRecyclePooled(void *src, const int64_t capacity, 
                                   const ScalarType scalar_t, const DeviceType device_t,
                                   const string &file_name, const string &method_name)
{
    switch (device_t)
    {
        case DeviceType::Host:
            {
                HostMemoryPool& h_mpool = getHostMPool();
                h_mpool.recyle(src, capacity, scalar_t, file_name, method_name);
                break;
            }
    #ifdef CUDA
        case DeviceType::CudaDevice:
            {
                CudaDeviceMemoryPool& cudev_mpool = getCuDeviceMPool();
                cudev_mpool.recyle(src, capacity, scalar_t, file_name, method_name);
                break;
            }
        case DeviceType::CudaPinned:
            {
                CudaPinnedMemoryPool& cupin_mpool = getCuPinnedMPool();
                cupin_mpool.recyle(src, capacity, scalar_t, file_name, method_name);
                break;
            }
        case DeviceType::CudaUnified:
            {
                CudaUnifiedMemoryPool& cuunif_mpool = getCuUnifiedMPool();
                cuunif_mpool.recyle(src, capacity, scalar_t, file_name, method_name);
                break;
            }
        case DeviceType::CudaZeroCpy:
            {
                CudaZeroCpyMemoryPool& cuzcpy_mpool = getCuZeroCpyMPool();
                cuzcpy_mpool.recyle(src, capacity, scalar_t, file_name, method_name);
                break;
            }
    #endif
    }
}


}; // namespace ndpp::ndpp_memory_pool

}; // namespace ndpp