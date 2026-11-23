// Thin Vulkan compute layer: buffer-device-address everywhere, no descriptor sets.
// Every kernel takes raw GPU pointers + scalars through push constants.
#pragma once
#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

struct vk_buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t * host = nullptr;   // persistent mapping (iGPU: everything is host visible)
    size_t size = 0;
    uint64_t addr = 0;          // device address of byte 0
    bool imported = false;      // host range is our anonymous mmap (host_read buffers)
};

struct vk_pipeline {
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    uint32_t push_size = 0;
    std::string name;
};

struct vk_spec {
    std::vector<uint32_t> values; // constant_id i = values[i]
};

class vk_context {
public:
    void init(bool verbose);
    void destroy();

    vk_buffer alloc(size_t bytes, const char * what, bool host_read = false);  // host_read: CPU-readable results
    void free(vk_buffer & b);

    vk_pipeline pipeline(const char * name, const uint32_t * spv, size_t spv_bytes, uint32_t push_size,
                         const vk_spec & spec = {}, uint32_t subgroup_size = 0);

    // command recording
    VkCommandBuffer begin(bool one_time = true);
    void dispatch(VkCommandBuffer cb, const vk_pipeline & p, const void * push, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    void dispatch_indirect(VkCommandBuffer cb, const vk_pipeline & p, const void * push, VkBuffer buf, VkDeviceSize offset);
    void barrier(VkCommandBuffer cb);        // compute -> compute
    void barrier_full(VkCommandBuffer cb);   // also transfers and indirect-dispatch arguments
    void end(VkCommandBuffer cb);
    void submit_wait(VkCommandBuffer cb);
    void submit(VkCommandBuffer cb);
    void wait();
    bool wait_timeout(uint64_t timeout_ns);
    void free_cmd(VkCommandBuffer cb);
    void timestamp(VkCommandBuffer cb, uint32_t idx, uint32_t reset_count = 4096);
    std::vector<double> read_timestamps(uint32_t n); // ms

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
    uint32_t mem_type = 0;
    float ts_period = 1.0f;
    uint32_t max_push = 128;
    size_t allocated = 0;
    size_t heap_bytes = 0;
    bool has_coopmat = false;
    bool has_int_dot = false;
    std::string device_name;
};

void vk_check(VkResult r, const char * what);
