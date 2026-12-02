import ndpp
import numpy as np


def _print_tensor(src):
    src_shape = src.get_sizes()
    for i in range(src_shape[0]):
        for j in range(src_shape[1]):
            for k in range(src_shape[2]):
                print(float(src[i][j][k]), ",", end="")
            print()
        print()
    print()


if __name__ == "__main__":

    if ndpp.check_cuda():
        device_id = 0
        device_t = ndpp.cuda_device
    else:
        device_id = -1
        device_t = ndpp.host

    #a = np.zeros((5,6,8))
    a = ndpp.full(5, (5,6,8), ndpp.float32, ndpp.device(device_t, device_id), True)
    print(a)
    b = ndpp.tensor()
    #b.from_numpy(a, ndpp.host, ndpp.host, ndpp.reference)
    b.from_tensor(a, ndpp.reference)
    b_shape = b.get_sizes()

    a_grad = a.get_grad()

    print("a_grad_shape:", a_grad.get_sizes(), "a_grad_strides:", a_grad.get_strides())
    print("requires_grad:", a.requires_grad())


    for i in range(b_shape[0]):
        for j in range(b_shape[1]):
            for k in range(b_shape[2]):
                b[i][j][k] = float(k + j * b_shape[2] + i * b_shape[1] * b_shape[2])

    b += 2
    b -= 2
    b = 2.0 * b 
    b = b / 2 

    if ndpp.check_cuda():
        print("=========")
        c = b.to(ndpp.int32, ndpp.cuda_device)
        c = c.to(ndpp.int64, ndpp.cuda_pinned)
        print( type(c))
        _print_tensor(c)
        print(c.get_sizes())
        print(c.get_strides())
        print(c.get_device())
        print(c.get_scalar())
        print("=========")

    for i in range(b_shape[0]):
        for j in range(b_shape[1]):
            for k in range(b_shape[2]):
                print(float(b[i][j][k]), ",", end="")
            print()
        print()
    print()

    #print(a)
    _print_tensor(a)

    print(b.get_sizes())
    print(b.get_strides())
    print(b.get_status())
    print(b.get_scalar())

    c = ndpp.tensor()
    c.from_tensor(b, ndpp.reference)
    print(c.get_sizes())
    print(c.get_strides())
    print(c.get_status())


    c_copy = c.clone(ndpp.host)
    print(c_copy.get_sizes())
    print(c_copy.get_strides())
    print(c_copy.get_status())