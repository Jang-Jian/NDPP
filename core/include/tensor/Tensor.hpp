#pragma once

#include <include/base/Scalar.hpp>
#include <include/base/DataProc.hpp>
#include <include/base/DataArch.hpp>
#include <include/base/DeviceProc.hpp>
#include <include/logging/Logging.hpp>
#include <include/tensor/TensorBase.hpp>
#include <include/memory/MemoryPool.hpp>
#include <include/tensor/TensorArithmetic.hpp>


namespace ndpp
{

/*
    Tensor: Representing a multi-dimensional array with a specific scalar type and device.
    Reference: https://docs.pytorch.org/cppdocs/api/aten/tensor.html
*/    
class Tensor : private ndpp_tensor_base::TensorDevice
{
public:
    Tensor() = default;
    inline Tensor(Tensor &&src);
    inline Tensor(const Tensor &src);

    virtual ~Tensor() = default;

    /* 
        Used for the specified situation.
        Tensor dst;
        dst = func(...);
    */
    inline Tensor& operator=(const Tensor &src);

    // Access specified element.
    inline Tensor operator[](int64_t index) const;


    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt8>::type   src);
    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt16>::type  src);
    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt32>::type  src);
    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt64>::type  src);
    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int8>::type    src);
    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int16>::type   src);
    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int32>::type   src);
    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int64>::type   src);
#ifdef HALF
    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float16>::type src);
#endif
    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float32>::type src);
    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float64>::type src);
    inline Tensor& operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Bool>::type    src);


    template<typename T>
    inline Tensor& operator+=(const T       b); // Tensor += scalar(template).
    inline Tensor& operator+=(const Scalar &b); // Tensor += Scalar.
    inline Tensor& operator+=(const Tensor &b); // Tensor += Tensor.

    template<typename T>
    inline Tensor& operator-=(const T       b); // Tensor -= scalar(template).
    inline Tensor& operator-=(const Scalar &b); // Tensor -= Scalar.
    inline Tensor& operator-=(const Tensor &b); // Tensor -= Tensor.

    template<typename T>
    inline Tensor& operator*=(const T       b); // Tensor *= scalar(template).
    inline Tensor& operator*=(const Scalar &b); // Tensor *= Scalar.
    inline Tensor& operator*=(const Tensor &b); // Tensor *= Tensor.

    template<typename T>
    inline Tensor& operator/=(const T       b); // Tensor /= scalar(template).
    inline Tensor& operator/=(const Scalar &b); // Tensor /= Scalar.
    inline Tensor& operator/=(const Tensor &b); // Tensor /= Tensor.


    template<typename T>
    friend inline Tensor operator+(const Tensor &a, const T       b); // Tensor + scalar(template).
    template<typename T>
    friend inline Tensor operator+(const T       a, const Tensor &b); // scalar(template) + Tensor.
    friend inline Tensor operator+(const Tensor &a, const Scalar &b); // Tensor + Scalar.
    friend inline Tensor operator+(const Scalar &a, const Tensor &b); // Scalar + Tensor.
    friend inline Tensor operator+(const Tensor &a, const Tensor &b); // Tensor + Tensor.


    template<typename T>
    friend inline Tensor operator-(const Tensor &a, const T       b); // Tensor - scalar(template).
    template<typename T>
    friend inline Tensor operator-(const T       a, const Tensor &b); // scalar(template) - Tensor.
    friend inline Tensor operator-(const Tensor &a, const Scalar &b); // Tensor - Scalar.
    friend inline Tensor operator-(const Scalar &a, const Tensor &b); // Scalar - Tensor.
    friend inline Tensor operator-(const Tensor &a, const Tensor &b); // Tensor - Tensor.

    template<typename T>
    friend inline Tensor operator*(const Tensor &a, const T       b); // Tensor * scalar(template).
    template<typename T>
    friend inline Tensor operator*(const T       a, const Tensor &b); // scalar(template) * Tensor.
    friend inline Tensor operator*(const Tensor &a, const Scalar &b); // Tensor * Scalar.
    friend inline Tensor operator*(const Scalar &a, const Tensor &b); // Scalar * Tensor.
    friend inline Tensor operator*(const Tensor &a, const Tensor &b); // Tensor * Tensor.

    template<typename T>
    friend inline Tensor operator/(const Tensor &a, const T       b); // Tensor / scalar(template).
    template<typename T>
    friend inline Tensor operator/(const T       a, const Tensor &b); // scalar(template) / Tensor.
    friend inline Tensor operator/(const Tensor &a, const Scalar &b); // Tensor / Scalar.
    friend inline Tensor operator/(const Scalar &a, const Tensor &b); // Scalar / Tensor.
    friend inline Tensor operator/(const Tensor &a, const Tensor &b); // Tensor / Tensor.


    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt8>::type()   const;
    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt16>::type()  const;
    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt32>::type()  const; 
    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt64>::type()  const; 
    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int8>::type()    const;
    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int16>::type()   const; 
    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int32>::type()   const;
    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int64>::type()   const;
#ifdef HALF
    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float16>::type() const;
#endif
    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float32>::type() const;
    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float64>::type() const;
    inline operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Bool>::type()    const;
    
    
    // Direct access to the underlying contiguous storage (data).
    inline void* data() const;

    // Direct access to the underlying contiguous storage (grad).
    inline void* grad() const;

    // Confirm the grad whether it exists.
    inline bool requiresGrad() const;

    // Get the dimension.
    inline size_t dim() const;

    // Get the element size on acutal use.
    // P.S elements() isn't necessarily same as allocations().
    inline size_t elements() const;

    // Get the actual size on memory allocation.
    // P.S allocations() isn't necessarily same as elements().
    inline size_t allocations() const;
    
    // Get the shape.
    inline IntArray sizes() const; 

    // Get the strides.
    inline IntArray strides() const; 

    // Get the ndpp_memory::ScalarType (data type).
    inline ndpp_memory::ScalarType scalar() const;

    // Get the ndpp_memory::DeviceType (memory type).
    inline ndpp_memory::DeviceType device() const;

    // Get the ndpp_memory::DeviceStatus (allocation status).
    inline ndpp_memory::DeviceStatus status() const; 

    // Get device id.
    inline int32_t getDeviceID() const;

    // Copy other Tensor to itself via ndpp_memory::DeviceType.
    inline void copy(const Tensor &src, const ndpp_memory::DeviceType dtype);

    // Copy other Pointer to itself via ndpp_memory::DeviceType.
    // P.S Used for memory addresses which have device id.
    inline void copy(void *data, void *grad, const IntArray &shape, const IntArray &strides, 
                     const ndpp_memory::ScalarType stype, 
                     const ndpp_memory::DeviceType data_dtype,
                     const ndpp_memory::DeviceType dst_dtype,
                     const int32_t id);

    // Clone itself to new Tensor via ndpp_memory::DeviceType.
    inline Tensor clone(const ndpp_memory::DeviceType dtype) const;

    // Slicing the input tensor along the selected dimension at the given index.
    // Reference:
    //  - https://docs.pytorch.org/docs/stable/generated/torch.select.html#torch.select
    //  - https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/templates/TensorBody.h#L327C12-L327C18
    Tensor select(int64_t row_index) const;

    // Convert self to new Tensor with ndpp_memory::ScalarType & ndpp_memory::DeviceType.
    Tensor to(const ndpp_memory::ScalarType stype, const ndpp_memory::DeviceType dtype) const;

    // Reference the data from other via pointer.
    inline void refer(void *data, void *grad, const IntArray &shape, const IntArray &strides, 
                      const ndpp_memory::ScalarType stype, const ndpp_memory::DeviceType dtype,
                      const int32_t id);

    // Reference the data from other via ndpp::Tensor.
    inline void refer(const Tensor &src);
    
    // Tensor migration (data, shape & strides).
    // P.S It will reset all pointers which comes from input to nullptr after pointer migration.
    inline void migrate(Tensor &src);

    // Tensor migration (data, shape & strides).
    // P.S It will reset all pointers which comes from input to nullptr after pointer migration.
    inline void migrate(void **data, void **grad, Integer **shape, Integer **strides, size_t &dim,
                        ndpp_memory::ScalarType &stype, ndpp_memory::DeviceType &data_dtype, 
                        ndpp_memory::DeviceType &info_dtype, ndpp_memory::DeviceStatus &dstatus, int16_t &id,
                        bool &requires_grad);

    // Tensor migration (data, shape & strides).
    // P.S It will reset all pointers which comes from input to nullptr after pointer migration.
    inline void migrate(void **data, void **grad, IntArray &shape, IntArray &strides,
                        ndpp_memory::ScalarType &stype, ndpp_memory::DeviceType &data_dtype, 
                        ndpp_memory::DeviceStatus &dstatus, int16_t &id, bool &requires_grad);                    
    
    // Allocate the memory with shape, strides, different ndpp_memory::ScalarType & different ndpp_memory::DeviceType.
    inline void zerosV(const IntArray &shape, const IntArray &strides,
                       const ndpp_memory::ScalarType stype, 
                       const ndpp_memory::Device &device,
                       const bool requires_grad);
    
    // Allocate the memory with shape, different ndpp_memory::ScalarType & different ndpp_memory::DeviceType.
    // P.S The stride will be calculated via shape, and the allocation will be moved to zerosV().
    inline void zerosB(const IntArray &shape, const ndpp_memory::ScalarType stype, 
                       const ndpp_memory::Device &device, const bool requires_grad);

    // Deallocate the memory.
    inline void destory();


private:
    // Convert single element to specific scalar type.
    // P.S It must be 0-dim and has single element inside.
    template<typename T>
    inline T toItem(const string &operator_name) const;
};

inline Tensor::Tensor(Tensor &&src) : ndpp_tensor_base::TensorDevice(std::move(src))
{
}

inline Tensor::Tensor(const Tensor &src) : ndpp_tensor_base::TensorDevice(src)
{
}

inline Tensor& Tensor::operator=(const Tensor &src)
{
    if (this != &src)
    {
        copy(src, src.device());
    }

    return *this;
}

inline Tensor Tensor::operator[](int64_t index) const
{
    return select(index);
}

template<typename T>
inline Tensor& Tensor::operator+=(const T b)
{
    ndpp_arithmetic::arithmeticForward(*this, Scalar(b), *this,
                                       ndpp_arithmetic::Arithmetic::Add,
                                       "template<typename T> Tensor::operator+=(const T b)");
    return *this;
}

inline Tensor& Tensor::operator+=(const Scalar &b)
{
    ndpp_arithmetic::arithmeticForward(*this, b, *this,
                                       ndpp_arithmetic::Arithmetic::Add,
                                       "Tensor::operator+=(const Scalar &b)");
    return *this;
}

inline Tensor& Tensor::operator+=(const Tensor &b)
{
    ndpp_arithmetic::arithmeticForward(*this, b, *this,
                                       ndpp_arithmetic::Arithmetic::Add, 
                                       "tTensor::operator+=(const Tensor &b)");
    return *this;
}

template<typename T>
inline Tensor& Tensor::operator-=(const T b)
{
    ndpp_arithmetic::arithmeticForward(*this, Scalar(b), *this,
                                       ndpp_arithmetic::Arithmetic::Subtract,
                                       "template<typename T> Tensor::operator-=(const T b)");
    return *this;
}

inline Tensor& Tensor::operator-=(const Scalar &b)
{
    ndpp_arithmetic::arithmeticForward(*this, Scalar(b), *this,
                                       ndpp_arithmetic::Arithmetic::Subtract,
                                       "Tensor::operator-=(const Scalar &b)");
    return *this;
}

inline Tensor& Tensor::operator-=(const Tensor &b)
{
    ndpp_arithmetic::arithmeticForward(*this, b, *this,
                                       ndpp_arithmetic::Arithmetic::Subtract,
                                       "Tensor::operator-=(const Tensor &b)");
    return *this;
}

template<typename T>
inline Tensor& Tensor::operator*=(const T b)
{
    ndpp_arithmetic::arithmeticForward(*this, Scalar(b), *this,
                                       ndpp_arithmetic::Arithmetic::Multiply,
                                       "template<typename T> Tensor::operator*=(const T b)");
    return *this;
}

inline Tensor& Tensor::operator*=(const Scalar &b)
{
    ndpp_arithmetic::arithmeticForward(*this, b, *this,
                                       ndpp_arithmetic::Arithmetic::Multiply,
                                       "Tensor::operator*=(const Scalar &b)");
    return *this;
}

inline Tensor& Tensor::operator*=(const Tensor &b)
{
    ndpp_arithmetic::arithmeticForward(*this, b, *this,
                                       ndpp_arithmetic::Arithmetic::Multiply,
                                       "Tensor::operator*=(const Tensor &b)");
    return *this;
}

template<typename T>
inline Tensor& Tensor::operator/=(const T b)
{
    ndpp_arithmetic::arithmeticForward(*this, Scalar(b), *this,
                                       ndpp_arithmetic::Arithmetic::Division,
                                       "template<typename T> Tensor::operator/=(const T b)");
    return *this;
}

inline Tensor& Tensor::operator/=(const Scalar &b)
{
    ndpp_arithmetic::arithmeticForward(*this, b, *this,
                                       ndpp_arithmetic::Arithmetic::Division,
                                       "Tensor::operator/=(const Scalar &b)");
    return *this;
}

inline Tensor& Tensor::operator/=(const Tensor &b)
{
    ndpp_arithmetic::arithmeticForward(*this, b, *this,
                                       ndpp_arithmetic::Arithmetic::Division, 
                                       "Tensor::operator/=(const Tensor &b)");
    return *this;
}

template<typename T>
inline Tensor operator+(const Tensor &a, const T b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, Scalar(b), c,
                                       ndpp_arithmetic::Arithmetic::Add,
                                       "template<typename T> operator+(const Tensor&, const T)");
    return c;
}

template<typename T>
inline Tensor operator+(const T a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(Scalar(a), b, c,
                                       ndpp_arithmetic::Arithmetic::Add,
                                       "template<typename T> operator+(const T, const Tensor&)");
    return c;
}

inline Tensor operator+(const Tensor &a, const Scalar &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c,
                                       ndpp_arithmetic::Arithmetic::Add, 
                                       "operator+(const Tensor&, const Scalar &b)");
    return c;
}

inline Tensor operator+(const Scalar &a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c,
                                       ndpp_arithmetic::Arithmetic::Add,
                                       "operator+(const Scalar&, const Tensor&)");
    return c;
}

inline Tensor operator+(const Tensor &a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c, 
                                       ndpp_arithmetic::Arithmetic::Add,
                                       "operator+(const Tensor&, const Tensor&)");
    return c;
}

template<typename T>
inline Tensor operator-(const Tensor &a, const T b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, Scalar(b), c,
                                       ndpp_arithmetic::Arithmetic::Subtract,
                                       "template<typename T> operator-(const Tensor&, const T)");
    return c;
}

template<typename T>
inline Tensor operator-(const T a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(Scalar(a), b, c,
                                       ndpp_arithmetic::Arithmetic::Subtract,
                                       "template<typename T> operator-(const T, const Tensor&)");
    return c;
}

inline Tensor operator-(const Tensor &a, const Scalar &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c,
                                       ndpp_arithmetic::Arithmetic::Subtract, 
                                       "operator-(const Tensor&, const Scalar &b)");
    return c;
}

inline Tensor operator-(const Scalar &a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c,
                                       ndpp_arithmetic::Arithmetic::Subtract, 
                                       "operator-(const Scalar&, const Tensor&)");
    return c;
}


inline Tensor operator-(const Tensor &a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c, 
                                       ndpp_arithmetic::Arithmetic::Subtract,
                                       "operator-(const Tensor&, const Tensor&)");
    return c;
}

template<typename T>
inline Tensor operator*(const Tensor &a, const T b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, Scalar(b), c,
                                       ndpp_arithmetic::Arithmetic::Multiply,
                                       "template<typename T> operator*(const Tensor&, const T)");
    return c;
}

template<typename T>
inline Tensor operator*(const T a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(Scalar(a), b, c,
                                       ndpp_arithmetic::Arithmetic::Multiply,
                                       "template<typename T> operator*(const T, const Tensor&)");
    return c;
}

inline Tensor operator*(const Tensor &a, const Scalar &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c,
                                       ndpp_arithmetic::Arithmetic::Multiply,
                                       "operator*(const Tensor&, const Scalar&)");
    return c;
}

inline Tensor operator*(const Scalar &a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c,
                                       ndpp_arithmetic::Arithmetic::Multiply,
                                       "operator*(const Scalar&, const Tensor&)");
    return c;
}

inline Tensor operator*(const Tensor &a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c, 
                                       ndpp_arithmetic::Arithmetic::Multiply,
                                       "operator*(const Tensor&, const Tensor&)");
    return c;
}

template<typename T>
inline Tensor operator/(const Tensor &a, const T b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, Scalar(b), c,
                                       ndpp_arithmetic::Arithmetic::Division,
                                       "template<typename T> operator/(const Tensor&, const T)");
    return c;
}

template<typename T>
inline Tensor operator/(const T a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(Scalar(a), b, c,
                                       ndpp_arithmetic::Arithmetic::Division,
                                       "template<typename T> operator/(const T, const Tensor&)");
    return c;
}

inline Tensor operator/(const Tensor &a, const Scalar &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c,
                                       ndpp_arithmetic::Arithmetic::Division, 
                                       "operator/(const Tensor&, const Scalar &b)");
    return c;
}

inline Tensor operator/(const Scalar &a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c,
                                       ndpp_arithmetic::Arithmetic::Division, 
                                       "operator/(const Scalar&, const Tensor &b)");
    return c;
}

inline Tensor operator/(const Tensor &a, const Tensor &b)
{
    Tensor c;
    ndpp_arithmetic::arithmeticForward(a, b, c, 
                                       ndpp_arithmetic::Arithmetic::Division,
                                       "operator/(const Tensor&, const Tensor&)");
    return c;
}

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt8>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::UInt8, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt8>)");   
    return *this;
}

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt16>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::UInt16, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt16>)");
    return *this;
}

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt32>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::UInt32, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt32>)");
    return *this;
}

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt64>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::UInt64, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt64>)");
    return *this;
}

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int8>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::Int8, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int8>)");
    return *this;
}

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int16>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::Int16, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int16>)");
    return *this;
}

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int32>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::Int32, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int32>)");
    return *this;
}

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int64>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::Int64, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int64>)");
    return *this;
}

#ifdef HALF

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float16>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::Float16, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float16>::type)");
    return *this;
}

#endif

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float32>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::Float32, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float32>)");
    return *this;
}

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float64>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::Float64, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float64>)");
    return *this;
}

inline Tensor& Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Bool>::type src)
{
    ndpp_memory::memset(data(), &src, scalar(), ndpp_memory::ScalarType::Bool, device(), allocations(), 
                        "Tensor.hpp", "Tensor::operator=(const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Bool>)");
    return *this;
}

inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt8>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt8>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt8>");
}

inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt16>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt16>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt16>");
}

inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt32>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt32>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt32>");
}

inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt64>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt64>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::UInt64>");
} 

inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int8>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int8>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int8>");
}

inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int16>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int16>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int16>");
}

inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int32>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int32>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int32>");
}
    
inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int64>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int64>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Int64>");
}

#ifdef HALF

inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float16>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float16>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float16>");
}

#endif

inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float32>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float32>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float32>");
}

inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float64>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float64>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float64>");
}

inline Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Bool>::type() const
{
    return toItem<ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Bool>::type>("Tensor::operator ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Bool>");
}

inline void* Tensor::data() const
{
    return DeviceDataPtr();
}

inline void* Tensor::grad() const
{
    return DeviceGradPtr();
}

inline bool Tensor::requiresGrad() const
{
    return RequiresGrad();
}

inline size_t Tensor::dim() const
{
    return DeviceDim();
}

inline size_t Tensor::elements() const
{
    return ndpp_data_arch::calcEleSize(sizes(), data());
}

inline size_t Tensor::allocations() const
{
    return ndpp_data_arch::calcAllocSize(sizes(), strides(), data(),
                                         "Tensor.hpp", "Tensor::allocations()");
}

inline IntArray Tensor::sizes() const
{
    return DeviceShape();
}

inline IntArray Tensor::strides() const
{
    return DeviceStrides();
}

inline ndpp_memory::ScalarType Tensor::scalar() const
{
    return DeviceSca();
}

inline ndpp_memory::DeviceType Tensor::device() const
{
    return DeviceTy();
}

inline ndpp_memory::DeviceStatus Tensor::status() const
{
    return DeviceSt();
}

inline int32_t Tensor::getDeviceID() const
{
    return static_cast<int32_t>(DeviceID());
}

inline void Tensor::copy(const Tensor &src, const ndpp_memory::DeviceType dtype)
{
    if (this != &src)
    {
        DeviceCopy(src.data(), src.grad(), src.scalar(), src.device(), dtype, 
                   src.sizes(), src.strides(), src.getDeviceID(), 
                   "Tensor.hpp", "Tensor::copy(const Tensor&, const ndpp_memory::DeviceType)");   
    }
}

inline void Tensor::copy(void *data, void *grad, const IntArray &shape, const IntArray &strides, 
                         const ndpp_memory::ScalarType stype, 
                         const ndpp_memory::DeviceType data_dtype,
                         const ndpp_memory::DeviceType dst_dtype,
                         const int32_t id)
{
    DeviceCopy(data, grad, stype, data_dtype, dst_dtype, shape, strides, static_cast<int16_t>(id), 
               "Tensor.hpp", 
               "Tensor::copy(void*, const IntArray&, const IntArray&, const ndpp_memory::ScalarType, const ndpp_memory::DeviceType, const ndpp_memory::DeviceType)");   
}

inline Tensor Tensor::clone(const ndpp_memory::DeviceType dtype) const
{
    Tensor _dst;
    _dst.copy(*this, dtype);
    return _dst;
}

inline void Tensor::refer(void *data, void *grad, const IntArray &shape, const IntArray &strides, 
                          const ndpp_memory::ScalarType stype, const ndpp_memory::DeviceType dtype,
                          const int32_t id)
{
    DeviceRefer(data, grad, shape, strides, stype, dtype, static_cast<int16_t>(id),
                "Tensor.hpp", "Tensor::refer(void*, const IntArray&, const IntArray&, const ndpp_memory::ScalarType, const ndpp_memory::DeviceType)");
}                          

inline void Tensor::refer(const Tensor &src)
{
    if (this != &src)
    {
        refer(src.data(), src.grad(), src.sizes(), src.strides(), 
              src.scalar(), src.device(), src.getDeviceID());
    }
}

inline void Tensor::migrate(Tensor &src)
{
    DeviceMigrate(src, "Tensor.hpp", "Tensor::migrate(Tensor&)");
}

inline void Tensor::migrate(void **data, void **grad, Integer **shape, Integer **strides, size_t &dim,
                            ndpp_memory::ScalarType &stype, ndpp_memory::DeviceType &data_dtype, 
                            ndpp_memory::DeviceType &info_dtype, ndpp_memory::DeviceStatus &dstatus, int16_t &id,
                            bool &requires_grad)
{
    DeviceMigrate(data, grad, shape, strides, dim,
                  stype, data_dtype, info_dtype, dstatus, id, requires_grad, 
                  "Tensor.hpp", 
                  "Tensor::migrate(void**, Integer**, Integer**, size_t&, ndpp_memory::ScalarType&, ndpp_memory::DeviceType&, ndpp_memory::DeviceType&, ndpp_memory::DeviceStatus&)");
}

inline void Tensor::migrate(void **data, void **grad, IntArray &shape, IntArray &strides,
                            ndpp_memory::ScalarType &stype, ndpp_memory::DeviceType &data_dtype, 
                            ndpp_memory::DeviceStatus &dstatus, int16_t &id, bool &requires_grad)
{
    if (shape.size() != strides.size())
    {
        ndpp_log::logger("Tensor.hpp", "Tensor::migrate(IntArray&)", ndpp_log::RuntimeType::Warn, 
                         "shape.size() differs from strides.size().", true);
        return;
    }
    if (shape.device() != strides.device())
    {
        ndpp_log::logger("Tensor.hpp", "Tensor::migrate(IntArray&)", ndpp_log::RuntimeType::Warn, 
                         "shape.device() differs from strides.device().", true);
        return;
    }
    if (shape.status() != strides.status())
    {
        ndpp_log::logger("Tensor.hpp", "Tensor::migrate(IntArray&)", ndpp_log::RuntimeType::Warn, 
                         "shape.status() differs from strides.status().", true);
        return;
    }

    size_t dim = 0;
    Integer *_shape = nullptr, *_strides = nullptr;
    ndpp_memory::DeviceType info_dtype = ndpp_memory::DeviceType::Host;
    ndpp::ndpp_memory::DeviceStatus info_dstatus = ndpp::ndpp_memory::DeviceStatus::Allocation;
    shape.migrateTo((Integer**)&_shape, dim, info_dtype, info_dstatus);
    strides.migrateTo((Integer**)&_strides, dim, info_dtype, info_dstatus);

    DeviceMigrate(data, grad, (Integer**)&_shape, (Integer**)&_strides, dim,
                  stype, data_dtype, info_dtype, dstatus, id, requires_grad, 
                  "Tensor.hpp", 
                  "Tensor::migrate(void**, IntArray&, IntArray&, ndpp_memory::ScalarType&, ndpp_memory::DeviceType&, ndpp_memory::DeviceStatus&)");
}

inline void Tensor::zerosV(const IntArray &shape, const IntArray &strides,
                           const ndpp_memory::ScalarType stype, 
                           const ndpp_memory::Device &device,
                           const bool requires_grad)
{
    DeviceAlloc(shape, strides, stype, device.dtype(), device.index(), requires_grad, 
                "Tensor.hpp", "Tensor::zerosV()");
}

inline void Tensor::zerosB(const IntArray &shape, const ndpp_memory::ScalarType stype, 
                           const ndpp_memory::Device &device, const bool requires_grad)
{
    IntArray strides;
    ndpp_data_arch::calcStrides(shape, stype, strides, ndpp_memory::DeviceType::Host,
                                "Tensor.hpp", "Tensor::zerosB()");
                                
    zerosV(shape, strides, stype, device, requires_grad);
}

void Tensor::destory()
{
    DeviceDeAlloc("Tensor.hpp", "Tensor::destory()");
}

template<typename T>
inline T Tensor::toItem(const string &operator_name) const
{
    if (dim() > 0)
    {
        ndpp_log::logger("Tensor.hpp", "Tensor::toItem()", ndpp_log::RuntimeType::Error, 
                         "Only one element tensors can be converted to Python scalars or C++ arithmetic types.", true);
        exit(EXIT_FAILURE);
    }

    return ndpp_memory::scalarPtrAccess<T>(data(), scalar(), device(), 0, "Tensor.hpp", "Tensor::toItem()");
}


}; // namespace ndpp