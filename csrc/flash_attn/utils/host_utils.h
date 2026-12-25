#pragma once


namespace flash {

inline __host__ hcDeviceProp_t hcGetCurrentDeviceProperties() {
    int deviceId{};
    hcGetDevice(&deviceId);
    hcDeviceProp_t dprops;
    hcGetDeviceProperties(&dprops, deviceId);
    return dprops;
}

}
