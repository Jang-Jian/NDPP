#pragma once

#include <iostream>

#include <include/base/DeviceProc.hpp>
#include <include/base/ScalarType.hpp>
#include <include/array/ArrayStype.hpp>

using namespace std;


namespace ndpp
{

namespace ndpp_tensor_base
{


/*
    TensorDevice: Used for ndpp::Tensor, which processes memory processing.
    
    P.S The default allocation TensorDevice() has these the settings in below.
    _data = nullptr.
    _shape = nullptr.
    _strides = nullptr.
    _dim = 0
    _stype = ndpp_memory::ScalarType::UInt8.
    _data_dtype = ndpp_memory::DeviceType::Host.
    _info_dtype = ndpp_memory::DeviceType::Host.
    _dstatus = ndpp_memory::DeviceStatus::Allocation.
*/
class TensorDevice
{
public:
    TensorDevice();
    TensorDevice(TensorDevice &&src);
    TensorDevice(const TensorDevice &src);
    
    virtual ~TensorDevice();

protected:
    void DeviceAlloc(const IntArray &shape, const IntArray &strides,
                     const ndpp_memory::ScalarType stype, const ndpp_memory::DeviceType &dtype, 
                     const int16_t id, const bool requires_grad,
                     const string &file_name, const string &method_name);

    void DeviceReset();

    void DeviceDeAlloc(const string &file_name, const string &method_name);

    void DeviceRefer(void *data, void *grad, const IntArray &shape, const IntArray &strides, 
                     const ndpp_memory::ScalarType stype, const ndpp_memory::DeviceType dtype, const int16_t id,
                     const string &file_name, const string &method_name);

    inline void DeviceMigrate(TensorDevice &src, const string &file_name, const string &method_name);

    void DeviceMigrate(void **data, void **grad, Integer **shape, Integer **strides, size_t &dim,
                       ndpp_memory::ScalarType &stype, ndpp_memory::DeviceType &data_dtype, ndpp_memory::DeviceType &info_dtype, 
                       ndpp_memory::DeviceStatus &dstatus, int16_t &id, bool &requires_grad, const string &file_name, const string &method_name);

    void DeviceCopy(const void *data, const void *grad, const ndpp_memory::ScalarType src_stype, 
                    const ndpp_memory::DeviceType src_dtype, 
                    const ndpp_memory::DeviceType dst_dtype, 
                    const IntArray &shape, const IntArray &strides, const int16_t id,
                    const string &file_name, const string &method_name);

    inline void* DeviceDataPtr() const;
    inline void* DeviceGradPtr() const;
    inline bool RequiresGrad() const;
    inline size_t DeviceDim() const;
    inline int16_t DeviceID() const;
    inline IntArray DeviceShape() const;
    inline IntArray DeviceStrides() const;
    inline ndpp_memory::ScalarType DeviceSca() const;
    inline ndpp_memory::DeviceType DeviceTy() const;
    inline ndpp_memory::DeviceStatus DeviceSt() const;

private:
    void *_data = nullptr;
    void *_grad = nullptr;
    Integer *_shape = nullptr;
    Integer *_strides = nullptr;
    size_t _dim = 0;
    bool _requires_grad = false;
    int16_t _id = -1;

    ndpp_memory::ScalarType _stype = ndpp_memory::ScalarType::UInt8;
    ndpp_memory::DeviceType _data_dtype = ndpp_memory::DeviceType::Host;
    ndpp_memory::DeviceType _info_dtype = ndpp_memory::DeviceType::Host;
    ndpp_memory::DeviceStatus _dstatus = ndpp_memory::DeviceStatus::Allocation;
};

inline void TensorDevice::DeviceMigrate(TensorDevice &src, const string &file_name, const string &method_name)
{
    DeviceMigrate((void**)&src._data, (void**)&src._grad, (Integer**)&src._shape, (Integer**)&src._strides, 
                  src._dim, src._stype, src._data_dtype, src._info_dtype, src._dstatus, src._id, 
                  src._requires_grad, file_name, method_name);
}

inline void* TensorDevice::DeviceDataPtr() const
{
    return this->_data;
}

inline void* TensorDevice::DeviceGradPtr() const
{
    return this->_grad;
}

inline bool TensorDevice::RequiresGrad() const
{
    return this->_requires_grad;
}

inline size_t TensorDevice::DeviceDim() const
{ 
    return this->_dim;
}

inline int16_t TensorDevice::DeviceID() const
{
    return this->_id;
}

inline IntArray TensorDevice::DeviceShape() const
{
    IntArray dst_shape;
    dst_shape.refer(this->_shape, this->_dim, this->_info_dtype);
    return dst_shape;
}

inline IntArray TensorDevice::DeviceStrides() const
{
    IntArray dst_strides;
    dst_strides.refer(this->_strides, this->_dim, this->_info_dtype);
    return dst_strides;
}

inline ndpp_memory::ScalarType TensorDevice::DeviceSca() const
{
    return this->_stype;
}

inline ndpp_memory::DeviceType TensorDevice::DeviceTy() const
{
    return this->_data_dtype;
}

inline ndpp_memory::DeviceStatus TensorDevice::DeviceSt() const
{
    return this->_dstatus;
}


}; // namespace ndpp::ndpp_tensor_base

}; // namespace ndpp