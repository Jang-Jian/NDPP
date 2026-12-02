from ndpp_cpython import _cc_device
from _ctypes_package import device_type, host


class device(_cc_device):
    """
    device: device configuration.
    """
    def __init__ (self, device_t: device_type = host, id: int = -1):
        _cc_device.__init__(self, device_t, id)

    def dtype(self) -> device_type:
        """
        device.dtype: Get the ndpp.device_type (memory type).
        
        :return: self device type.
        :rtype: ndpp.device_type.
        """
        return device_type(self._cc_dtype())
    
    def index(self) -> int:
        """
        device.index: Get the device id which saved in.
        
        :return: self device index.
        :rtype: int.
        """
        return self._cc_index()