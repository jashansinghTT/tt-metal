// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>

namespace tt::tt_metal {

class AllocatorImpl;
class Buffer;

// Trace allocation safety state of one allocator (see TraceCorrectness.md). With TT_METAL_TRACE_ALLOC_TRACKING, it
// keeps, per active trace, the buffers allocated after that trace's capture that are still alive, with the allocation
// context of each. Without it, it only keeps which traces are active, to warn on allocation.
//
// THREAD SAFETY: not thread safe on its own. The AllocatorImpl that owns it notifies it of allocations, frees and
// trace registrations, and holds its own mutex for every call.
class TraceAllocationTracker {
public:
    // Reads the trace allocation options, which are fixed for the process.
    TraceAllocationTracker();

    bool tracking_enabled() const { return tracking_enabled_; }

    // Notifications from the owning allocator. The inline checks keep them cheap while nothing is tracked.
    // Before an allocation: warns, once per thread, while a trace is active and tracking is off.
    void verify_safe_allocation() const;
    // After `buffer` was allocated.
    void on_allocate(const Buffer* buffer) {
        if (tracking_enabled_ && !unsafe_tracked_ids_by_manager_and_trace_.empty()) [[unlikely]] {
            this->record_allocation_if_unsafe(buffer);
        }
    }
    // After the buffer with this Buffer::unique_id() was freed.
    void on_deallocate(size_t buffer_unique_id) {
        if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
            this->record_deallocation(buffer_unique_id);
        }
    }
    // After every buffer was freed at once.
    void on_deallocate_all() {
        if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
            this->record_all_deallocations();
        }
    }

    // Trace lifecycle and queries, from the trace allocation tracker API through the owning allocator.
    void register_active_trace(SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id);
    void unregister_active_trace(SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id);
    void unregister_active_traces(SubDeviceManagerId manager_id);
    std::unordered_map<size_t, std::string> get_unsafe_tracked_ids(
        SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id) const;
    void remove_unsafe_tracked_id(size_t buffer_unique_id);
    // Adds the Buffer::unique_id() of every buffer that is unsafe for some trace to `ids`.
    void collect_unsafe_tracked_ids(std::unordered_set<size_t>& ids) const;
    // Forgets every trace and buffer.
    void clear();

private:
    void record_allocation_if_unsafe(const Buffer* buffer);
    void record_deallocation(size_t buffer_unique_id);
    void record_all_deallocations();
    void retire_buffer_if_unreferenced(size_t buffer_unique_id);
    bool in_corruptible_allocation_scope() const;

    bool allocations_unsafe_ = false;
    const bool tracking_enabled_;
    const bool traceback_capture_enabled_;
    const bool skip_program_cache_;
    std::unordered_map<SubDeviceManagerId, std::unordered_set<distributed::MeshTraceId>> active_traces_by_manager_;
    std::unordered_map<SubDeviceManagerId, std::unordered_map<distributed::MeshTraceId, std::unordered_set<size_t>>>
        unsafe_tracked_ids_by_manager_and_trace_;
    std::unordered_map<size_t, std::string> unsafe_allocation_contexts_;
};

// Process-wide and thread-local implementation state used by the trace allocation diagnostics layer.
void push_corruptible_allocation_scope(const std::vector<const TraceAllocationTracker*>& trackers);
void pop_corruptible_allocation_scope();
std::vector<size_t> drain_pending_traceback_ids();
std::unordered_set<size_t> get_all_unsafe_tracked_ids();
void register_traceback_allocator(AllocatorImpl* allocator);
void unregister_traceback_allocator(AllocatorImpl* allocator);

}  // namespace tt::tt_metal
