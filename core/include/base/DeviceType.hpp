#pragma once


namespace ndpp
{

namespace ndpp_memory
{

// DeviceType: Device(Memory) type.   
enum class DeviceType;

// Device: Device configuration.
class Device;


constexpr const char* _HostStr         = "host";
#ifdef CUDA
constexpr const char* _CudaDeviceStr   = "cuda_device";
constexpr const char* _CudaPinnedStr   = "cuda_pinned";
constexpr const char* _CudaUnifiedStr  = "cuda_unified";
constexpr const char* _CudaZeroCpyStr  = "cuda_zerocpy";
#endif


enum class DeviceType
{
    // Host: Host(Paged) memory allocation.
    Host        = 0,

#ifdef CUDA
    // CudaDevice: Cuda device memory allocation.
    CudaDevice  = 1,

    // CudaPinned: Cuda pinned(paged-Locked) memory allocation.
    CudaPinned  = 2,

    // CudaPinned: Cuda pinned(paged-Locked) memory allocation.
    CudaUnified = 3,

    // CudaZeroCpy: Cuda zero-copy memory allocation.
    CudaZeroCpy = 4
#endif
};


class Device
{
public:
    inline Device(const DeviceType device_t = DeviceType::Host, 
                  const int32_t id = -1) noexcept : 
                  _device_t(device_t), _id(static_cast<int16_t>(id)) 
    {
        switch (this->_device_t)
        {
            case DeviceType::Host:
                if (this->_id != -1) { this->_id = -1; }
                break;
        #ifdef CUDA
            case DeviceType::CudaDevice:
            case DeviceType::CudaPinned:
            case DeviceType::CudaUnified:
            case DeviceType::CudaZeroCpy:
                if (this->_id < 0) { this->_id = 0; }
                break;
        #endif
        }
    }

    // Get the DeviceType.
    inline DeviceType dtype() const
    {
        return this->_device_t;
    }

    // Get the device id which saved in.
    inline int32_t index() const
    {
        return static_cast<int32_t>(this->_id);
    }

private:
    DeviceType _device_t;
    int16_t _id;
};


}; // namespace ndpp::ndpp_memory

}; // namespace ndpp