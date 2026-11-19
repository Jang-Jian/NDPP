#include <include/base/DataProc.hpp>
#include <include/logging/Logging.hpp>
#include <include/memory/MemoryPool.hpp>


namespace ndpp
{

namespace ndpp_memory
{

MemoryPool::MemoryPool(const DeviceType device_t) : _device_t(device_t)
{
}

MemoryPool::~MemoryPool() 
{
    destory("MemoryPool.cpp", "MemoryPool::~MemoryPool()");
}

void* MemoryPool::assign(const int64_t capacity, const ScalarType scalar_t,
                         const string &file_name, const string &method_name) 
{
    if (capacity <= 0) 
    {
        return nullptr;
    }

    try
    {
        std::lock_guard<std::mutex> lock(this->mutex_);

        /*cout << "(MemoryPool::assign): " <<
                               ", scalar_t: " << (int)scalar_t <<
                               ", device_t: " << (int)this->_device_t << endl;*/

        // Best-fit: choose the smallest sufficient block.
        std::size_t best = this->free_blocks_.size();

        for (std::size_t i = 0; i < free_blocks_.size(); ++i) 
        {
            //cout << "free_blocks_[i].capacity, capacity: " << this->free_blocks_[i].capacity << ", " << capacity << endl;
            //cout << "this->free_blocks_[i].scalar_t, scalar_t: " << (int)this->free_blocks_[i].scalar_t << ", " << (int)scalar_t << endl;
            if (this->free_blocks_[i].capacity >= capacity &&
                (best == this->free_blocks_.size() || this->free_blocks_[i].capacity < this->free_blocks_[best].capacity) &&
                (this->free_blocks_[i].scalar_t == scalar_t)) 
            {
                // to do ... check here for shape & strides.
                best = i;
            }
        }

        if (best != this->free_blocks_.size()) 
        {
            void *ptr = this->free_blocks_[best].ptr;
            this->free_blocks_.erase(this->free_blocks_.begin() + best);
            
            //std::fill(ptr, ptr + count, 0.0f);

            const ndpp_memory::ScalarTypeToCppType<ndpp_memory::ScalarType::Float32>::type _zero = 0.0f;
            ndpp_memory::memset(ptr, &_zero, scalar_t, ndpp_memory::ScalarType::Float32, 
                                this->_device_t, capacity, file_name, method_name);


            //std::cout << "[POOL REUSE] ptr="
            //<< static_cast<void*>(ptr)
            //<< std::endl;
            return ptr;
        }

        //float* ptr = new float[count]();
        //std::cout << "[NEW ALLOCATION] ptr="
        //  << static_cast<void*>(ptr)
        //  << std::endl;

        return ndpp_memory::mixScalarAlloc(capacity, scalar_t, this->_device_t, 
                                           file_name, method_name);

        // Critical section
    }
    catch (const std::system_error& e)
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Error, 
                         "In ndpp::ndpp_memory::MemoryPool::assign, mutex error: " + string(e.what()) + ".", true);
    }

    return nullptr;
}

void MemoryPool::recyle(void *ptr, const int64_t capacity, const ScalarType scalar_t,
                        const string &file_name, const string &method_name) 
{
    if (!ptr) 
    {
        return;
    }

    try
    {
        std::lock_guard<std::mutex> lock(this->mutex_);

        Block _bk;
        _bk.ptr = ptr;
        _bk.capacity = capacity;
        _bk.scalar_t = scalar_t;

        // cout << "(MemoryPool::recyle) ptr: " << _bk.ptr << 
        //                        ", capacity: " << _bk.capacity <<
        //                        ", scalar_t: " << (int) _bk.scalar_t  <<
        //                        ", device_t: " << (int)this->_device_t << endl;

        this->free_blocks_.push_back(_bk);

        //std::cout << "[POOL RETURN] ptr="
        //  << static_cast<void*>(ptr)
        //  << std::endl;
        // Critical section
    }
    catch (const std::system_error& e)
    {
        ndpp_log::logger(file_name, method_name, ndpp_log::RuntimeType::Error, 
                         "In ndpp::ndpp_memory::MemoryPool::recyle, mutex error: " + string(e.what()) + ".", true);
    }
}

void MemoryPool::destory(const string &file_name, const string &method_name) 
{
    std::lock_guard<std::mutex> lock(this->mutex_);

    
    for (const Block& block : this->free_blocks_) 
    {
        cout << "(MemoryPool::destory) ptr: " << block.ptr << 
                               ", scalar_t: " << (int)block.scalar_t <<
                               ", device_t: " << (int)this->_device_t << endl;
        ndpp_memory::mixScalarDeAlloc(block.ptr, block.scalar_t, this->_device_t,
                                      file_name, method_name);
    }

    this->free_blocks_.clear();
}

}; // namespace ndpp::ndpp_memory_pool

}; // namespace ndpp