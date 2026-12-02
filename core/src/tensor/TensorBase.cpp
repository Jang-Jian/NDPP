#include <include/base/DataArch.hpp>
#include <include/base/DeviceProc.hpp>
#include <include/base/ScalarType.hpp>
#include <include/tensor/TensorBase.hpp>
#include <include/memory/MemoryPool.hpp>


namespace ndpp
{

namespace ndpp_tensor_base
{

// Get Info's ndpp_memory::DeviceType via data's ndpp_memory::DeviceType.
static inline ndpp::ndpp_memory::DeviceType getInfoTyByDataTy(const ndpp::ndpp_memory::DeviceType data_dtype)
{
    switch (data_dtype)
    {
        case ndpp::ndpp_memory::DeviceType::Host:
            return ndpp::ndpp_memory::DeviceType::Host;   

    #ifdef CUDA
        case ndpp::ndpp_memory::DeviceType::CudaDevice:
        case ndpp::ndpp_memory::DeviceType::CudaPinned:
        case ndpp::ndpp_memory::DeviceType::CudaUnified:
        case ndpp::ndpp_memory::DeviceType::CudaZeroCpy:
            return ndpp::ndpp_memory::DeviceType::CudaZeroCpy;
    #endif
    }

    return ndpp::ndpp_memory::DeviceType::Host;
}


TensorDevice::TensorDevice()
{
    DeviceReset();
}

TensorDevice::TensorDevice(TensorDevice &&src)
{
    DeviceMigrate((void**)&src._data, (void**)&src._grad, (Integer**)&src._shape, (Integer**)&src._strides, 
                  src._dim, src._stype, src._data_dtype, src._info_dtype, src._dstatus, src._id, src._requires_grad,
                  "TensorBase.cpp", "TensorDevice::TensorDevice(TensorDevice&&");
}

TensorDevice::TensorDevice(const TensorDevice &src)
{
    if (this == &src)
    {
        return;
    }

    switch (src.DeviceSt())
    {
    case ndpp_memory::DeviceStatus::Allocation:
        DeviceCopy(src._data, src._grad, src._stype, src._data_dtype, src._data_dtype, 
                   src.DeviceShape(), src.DeviceStrides(), src._id, 
                   "TensorDevice.cpp", "TensorDevice::TensorDevice(const TensorDevice&)");
        break;
    case ndpp_memory::DeviceStatus::Reference:
        DeviceRefer(src._data, src._grad, src.DeviceShape(), src.DeviceStrides(), src._stype, src._data_dtype, src._id,
                    "TensorDevice.cpp", "TensorDevice::TensorDevice(const TensorDevice&)");
        break;
    }
}

TensorDevice::~TensorDevice()
{
    DeviceDeAlloc("TensorDevice.cpp", "TensorDevice<T>::~TensorDevice()");
}

void TensorDevice::DeviceAlloc(const IntArray &shape, const IntArray &strides,
                               const ndpp_memory::ScalarType stype, const ndpp_memory::DeviceType &dtype, 
                               const int16_t id, const bool requires_grad,
                               const string &file_name, const string &method_name)
{
    DeviceDeAlloc(file_name, method_name);

    // Get actual shape & strides.
    IntArray _act_shape, _act_strides;
    ndpp_data_arch::calcShape(shape, strides, _act_shape, ndpp_memory::DeviceType::Host,
                              file_name, method_name);
    ndpp_data_arch::calcStrides(_act_shape, stype, _act_strides, ndpp_memory::DeviceType::Host,
                                file_name, method_name);
    
    // Get allocated size without pointer.
    size_t _act_size = ndpp_data_arch::calcAllocSize(_act_shape, _act_strides, nullptr, 
                                                     file_name, method_name);
    
    // Assign '_stype'(ndpp::ndpp_memory::ScalarType), '_data_type'(ndpp::ndpp_memory::DeviceType)
    this->_stype = stype;  
    
    // Assign '_data_type'(ndpp::ndpp_memory::DeviceType).
    this->_data_dtype = dtype;
    this->_id = id;

#ifdef CUDA
    if (dtype == ndpp_memory::DeviceType::CudaDevice  ||
        dtype == ndpp_memory::DeviceType::CudaPinned  ||
        dtype == ndpp_memory::DeviceType::CudaUnified ||
        dtype == ndpp_memory::DeviceType::CudaZeroCpy)
    {
        //cout << "TensorDevice::DeviceAlloc() index: " << id << endl;
        ndpp::ndpp_memory::ndpp_cuda::cudaExecDevice(static_cast<int>(id), file_name, method_name);
    }
#endif
    
    // Assign '_info_dtype'(ndpp::ndpp_memory::DeviceType), and alloacate '_dim' '_shape' & '_strides'.
    if (_act_size > 0)
    {
        this->_info_dtype = getInfoTyByDataTy(this->_data_dtype);

        this->_dim = shape.size();
        // this->_shape = ndpp_memory::mixMemoryAlloc<Integer>(this->_dim, this->_info_dtype, 
        //                                                     file_name, method_name);
        // this->_strides = ndpp_memory::mixMemoryAlloc<Integer>(this->_dim, this->_info_dtype, 
        //                                                       file_name, method_name);

        this->_shape = static_cast<Integer*>(ndpp_memory::mixScalarAllocPooled(this->_dim, IntegerScalar_t, this->_info_dtype, this->_id, 
                                                                               file_name, method_name));
        this->_strides = static_cast<Integer*>(ndpp_memory::mixScalarAllocPooled(this->_dim, IntegerScalar_t, this->_info_dtype, this->_id,  
                                                                                 file_name, method_name));

        ndpp_memory::mixMemoryCopy(shape.data(), shape.device(),
                                   this->_shape, this->_info_dtype, this->_dim,
                                   file_name, method_name);    
        ndpp_memory::mixMemoryCopy(_act_strides.data(), _act_strides.device(),
                                   this->_strides, this->_info_dtype, this->_dim,
                                   file_name, method_name);
    }
    else
    {
        _act_size = 1;
        this->_dim = 0;
        this->_shape = nullptr;
        this->_strides = nullptr;
    }

    // Alloacate '_data' & assign '_dstatus'(ndpp::ndpp_memory::DeviceStatus)..
    this->_dstatus = ndpp_memory::DeviceStatus::Allocation;
    // this->_data = ndpp_memory::mixScalarAlloc(_act_size, this->_stype, this->_data_dtype, 
    //                                           file_name, method_name);
    this->_data = ndpp_memory::mixScalarAllocPooled(_act_size, this->_stype, this->_data_dtype, this->_id, 
                                                    file_name, method_name);

    if (requires_grad)
    {
        this->_requires_grad = true;
        // this->_grad = ndpp_memory::mixScalarAlloc(_act_size, this->_stype, this->_data_dtype, 
        //                                           file_name, method_name);
        this->_grad = ndpp_memory::mixScalarAllocPooled(_act_size, this->_stype, this->_data_dtype, this->_id, 
                                                        file_name, method_name);
    }


    if (!this->_data || (requires_grad && !this->_grad))
    {
        DeviceDeAlloc(file_name, method_name);

        if (!this->_data)
        {
            ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                             "Due to nullptr of this->_data allocation, it has destoryed other releated buffers (this->_shape & this->_strides).", true);
        }

        if (requires_grad && !this->_grad)
        {
            ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                             "Due to nullptr of this->_grad allocation, it has destoryed other releated buffers (this->_shape & this->_strides).", true);
        }
    }
}

void TensorDevice::DeviceReset()
{
    this->_data = nullptr;
    this->_grad = nullptr;
    this->_shape = nullptr;
    this->_strides = nullptr;
    this->_dim = 0;
    this->_id = -1;
    this->_requires_grad = false;

    this->_stype = ndpp_memory::ScalarType::UInt8;
    this->_data_dtype = ndpp_memory::DeviceType::Host;
    this->_info_dtype = ndpp_memory::DeviceType::Host;
    this->_dstatus = ndpp_memory::DeviceStatus::Allocation;
}

void TensorDevice::DeviceDeAlloc(const string &file_name, const string &method_name)
{
    if (this->_dstatus == ndpp_memory::DeviceStatus::Allocation)
    {
        // ndpp_memory::mixScalarDeAlloc(this->_data, this->_stype, this->_data_dtype, file_name, method_name);
        // ndpp_memory::mixScalarDeAlloc(this->_grad, this->_stype, this->_data_dtype, file_name, method_name);
        // ndpp_memory::mixMemoryDeAlloc(this->_shape, this->_info_dtype, file_name, method_name);
        // ndpp_memory::mixMemoryDeAlloc(this->_strides, this->_info_dtype, file_name, method_name);

        IntArray _shape_arr, _strides_arr;
        _shape_arr.refer(this->_shape, this->_dim, this->_info_dtype);
        _strides_arr.refer(this->_strides, this->_dim, this->_info_dtype);
        
        // Get actual shape & strides.
        IntArray _act_shape, _act_strides;
        ndpp_data_arch::calcShape(_shape_arr, _strides_arr, _act_shape, ndpp_memory::DeviceType::Host,
                                  file_name, method_name);
        ndpp_data_arch::calcStrides(_act_shape, this->_stype, _act_strides, ndpp_memory::DeviceType::Host,
                                    file_name, method_name);
    
        // Get allocated size with pointer.
        const int64_t _act_size = static_cast<int64_t>(ndpp_data_arch::calcAllocSize(_act_shape, _act_strides, this->_data, 
                                                                                     file_name, method_name));
        
        // Handled via memory pool.
        ndpp_memory::mixScalarRecyclePooled(this->_data, _act_size, 
                                            this->_stype, this->_data_dtype, this->_id, 
                                            file_name, method_name);
        ndpp_memory::mixScalarRecyclePooled(this->_grad, _act_size, 
                                            this->_stype, this->_data_dtype, this->_id, 
                                            file_name, method_name);
        ndpp_memory::mixScalarRecyclePooled(this->_shape, this->_dim, 
                                            IntegerScalar_t, this->_info_dtype, this->_id, 
                                            file_name, method_name);
        ndpp_memory::mixScalarRecyclePooled(this->_strides, this->_dim, 
                                            IntegerScalar_t, this->_info_dtype, this->_id, 
                                            file_name, method_name);
    }
    
    DeviceReset();
}

void TensorDevice::DeviceRefer(void *data, void *grad, const IntArray &shape, const IntArray &strides, 
                               const ndpp_memory::ScalarType stype, const ndpp_memory::DeviceType dtype, const int16_t id,
                               const string &file_name, const string &method_name)
{
    if (this->_data && this->_data == data && 
        this->_dstatus == ndpp_memory::DeviceStatus::Allocation)
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The data pointer is same as input's data (same object). It won't reference.", true);
        return;
    }

    if (this->_grad && this->_grad == grad && 
        this->_dstatus == ndpp_memory::DeviceStatus::Allocation)
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The grad pointer is same as input's grad (same object). It won't reference.", true);
        return;
    }

    if (this->_shape && this->_shape == shape.data() && 
        this->_dstatus == ndpp_memory::DeviceStatus::Allocation)
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The shape pointer is same as input's shape (same object). It won't reference.", true);
        return;
    }

    if (this->_strides && this->_strides == strides.data() && 
        this->_dstatus == ndpp_memory::DeviceStatus::Allocation)
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The strides pointer is same as input's strides (same object). It won't reference.", true);
        return;
    }

    DeviceDeAlloc(file_name, method_name);

    ndpp_memory::DeviceType _expect_dtype = getInfoTyByDataTy(dtype);

    if (shape.data() && _expect_dtype != shape.device())
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The shape's DeviceType differs from expectation. It won't reference.", true);
        return;
    }

    if (strides.data() &&  _expect_dtype != strides.device())
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The strides's DeviceType differs from expectation. It won't reference.", true);
        return;
    }

    size_t shape_dim = shape.size();
    size_t strides_dim = strides.size();

    if (shape_dim == strides_dim)
    {
        this->_dim = shape_dim;

        this->_data = data;
        this->_grad = grad; 
        this->_stype = stype; 
        this->_id = id;
        this->_data_dtype = dtype;
        this->_dstatus = ndpp_memory::DeviceStatus::Reference;
        this->_info_dtype = _expect_dtype;

        this->_requires_grad = (this->_grad) ? true : false;
        

        this->_shape = shape.data();
        this->_strides = strides.data();
        /*this->_shape = ndpp_memory::mixMemoryAlloc<Integer>(this->_dim, this->_info_dtype, 
                                                            file_name, method_name);
        this->_strides = ndpp_memory::mixMemoryAlloc<Integer>(this->_dim, this->_info_dtype, 
                                                              file_name, method_name);                                                    

        ndpp_memory::mixMemoryCopy(shape.data(), shape.device(),
                                   this->_shape, this->_info_dtype, this->_dim,
                                   file_name, method_name);    
        ndpp_memory::mixMemoryCopy(strides.data(), strides.device(),
                                   this->_strides, this->_info_dtype, this->_dim,
                                   file_name, method_name);*/
    }
    else
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The shape's dim differs from strides's dim. It won't reference.", true);
    }
}

void TensorDevice::DeviceMigrate(void **data, void **grad, Integer **shape, Integer **strides, size_t &dim,
                                 ndpp_memory::ScalarType &stype, ndpp_memory::DeviceType &data_dtype, ndpp_memory::DeviceType &info_dtype, 
                                 ndpp_memory::DeviceStatus &dstatus, int16_t &id, bool &requires_grad, const string &file_name, const string &method_name)
{
    if (this->_data && data[0] && this->_data == data[0])
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The data pointer is same as input's data (same object). It won't migrate.", true);
        return;
    }
    
    if (this->_grad && grad[0] && this->_grad == grad[0])
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The grad pointer is same as input's grad (same object). It won't migrate.", true);
        return;
    }
    
    if (this->_shape && shape[0] && this->_shape == shape[0])
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The shape pointer is same as input's shape (same object). It won't migrate.", true);
        return;
    }

    if (this->_strides && strides[0] && this->_strides == strides[0])
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The strides pointer is same as input's strides (same object). It won't migrate.", true);
        return;
    }

    DeviceDeAlloc(file_name, method_name);

    this->_shape = shape[0];
    this->_strides = strides[0];
    this->_data = data[0];
    this->_grad = grad[0];
    this->_dim = dim;
    this->_id = id;
    this->_stype = stype;
    this->_data_dtype = data_dtype;
    this->_info_dtype = info_dtype;
    this->_dstatus = dstatus;

    this->_requires_grad = (this->_grad) ? true : false;

    shape[0] = nullptr;
    strides[0] = nullptr;
    data[0] = nullptr;
    grad[0] = nullptr;
    dim = 0;
    id = -1;
    requires_grad = false;
    stype = ndpp_memory::ScalarType::UInt8;
    data_dtype = ndpp_memory::DeviceType::Host;
    info_dtype = ndpp_memory::DeviceType::Host;
    dstatus = ndpp_memory::DeviceStatus::Allocation;
}

void TensorDevice::DeviceCopy(const void *data, const void *grad, const ndpp_memory::ScalarType src_stype, 
                              const ndpp_memory::DeviceType src_dtype, 
                              const ndpp_memory::DeviceType dst_dtype, 
                              const IntArray &shape, const IntArray &strides, const int16_t id,
                              const string &file_name, const string &method_name)
{
    if (this->_data && this->_data == data && 
        this->_dstatus == ndpp_memory::DeviceStatus::Allocation)
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The data pointer is same as input's data (same object). It won't copy.", true);
        return;
    }

    if (this->_grad && this->_grad == grad && 
        this->_dstatus == ndpp_memory::DeviceStatus::Allocation)
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                        "The grad pointer is same as input's grad (same object). It won't copy.", true);
        return;
    }

    if (this->_shape && this->_shape == shape.data() && 
        this->_dstatus == ndpp_memory::DeviceStatus::Allocation)
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The shape pointer is same as input's shape (same object). It won't copy.", true);
        return;
    }

    if (this->_strides && this->_strides == strides.data() && 
        this->_dstatus == ndpp_memory::DeviceStatus::Allocation)
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Warn, 
                         "The shape strides is same as input's strides (same object). It won't copy.", true);
        return;
    }

    DeviceDeAlloc(file_name, method_name);

    if (!data)
    {
        return;
    }

    size_t shape_dim = shape.size();
    size_t strides_dim = strides.size();

    if (shape_dim == strides_dim)
    {
        this->_id = id;
        this->_dim = shape_dim;
        this->_stype = src_stype; 
        this->_data_dtype = dst_dtype;
        this->_info_dtype = getInfoTyByDataTy(this->_data_dtype);
        this->_dstatus = ndpp_memory::DeviceStatus::Allocation;
        
        // Get allocated size with 'src' ptr.
        size_t _act_size = ndpp_data_arch::calcAllocSize(shape, strides, data, 
                                                         file_name, method_name);   

        // this->_data = ndpp_memory::mixScalarAlloc(_act_size, this->_stype, this->_data_dtype, 
        //                                           file_name, method_name);
        // this->_shape = ndpp_memory::mixMemoryAlloc<Integer>(this->_dim, this->_info_dtype, 
        //                                                     file_name, method_name);
        // this->_strides = ndpp_memory::mixMemoryAlloc<Integer>(this->_dim, this->_info_dtype, 
        //                                                       file_name, method_name);

        this->_shape = static_cast<Integer*>(ndpp_memory::mixScalarAllocPooled(this->_dim, IntegerScalar_t, this->_info_dtype, this->_id,
                                                                               file_name, method_name));
        this->_strides = static_cast<Integer*>(ndpp_memory::mixScalarAllocPooled(this->_dim, IntegerScalar_t, this->_info_dtype, this->_id,
                                                                                 file_name, method_name));
        this->_data = ndpp_memory::mixScalarAllocPooled(_act_size, this->_stype, this->_data_dtype, this->_id,
                                                        file_name, method_name);


    #ifdef CUDA
        if (this->_data_dtype == ndpp_memory::DeviceType::CudaDevice  ||
            this->_data_dtype == ndpp_memory::DeviceType::CudaPinned  ||
            this->_data_dtype == ndpp_memory::DeviceType::CudaUnified ||
            this->_data_dtype == ndpp_memory::DeviceType::CudaZeroCpy)
        {
            //cout << "TensorDevice::DeviceCopy() index: " << this->_id << endl;
            ndpp::ndpp_memory::ndpp_cuda::cudaExecDevice(static_cast<int>(this->_id), file_name, method_name);
        }
    #endif


        if (grad)
        {
            // this->_grad = ndpp_memory::mixScalarAlloc(_act_size, this->_stype, this->_data_dtype, 
            //                                           file_name, method_name);
            this->_grad = ndpp_memory::mixScalarAllocPooled(_act_size, this->_stype, this->_data_dtype, this->_id,
                                                            file_name, method_name);

            ndpp_memory::mixScalarCopy(grad, src_dtype, 
                                       this->_grad, this->_data_dtype, this->_stype, _act_size,
                                       file_name, method_name);

            this->_requires_grad = true;
        }

        ndpp_memory::mixScalarCopy(data, src_dtype, 
                                   this->_data, this->_data_dtype, this->_stype, _act_size,
                                   file_name, method_name);

        ndpp_memory::mixMemoryCopy(shape.data(), shape.device(),
                                   this->_shape, this->_info_dtype, this->_dim,
                                   file_name, method_name);    
        ndpp_memory::mixMemoryCopy(strides.data(), strides.device(),
                                   this->_strides, this->_info_dtype, this->_dim,
                                   file_name, method_name);
    }
}


}; // namespace ndpp::ndpp_tensor_base

}; // namespace ndpp