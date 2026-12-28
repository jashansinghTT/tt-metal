// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/indestructible.hpp>
#include <tt-logger/tt-logger.hpp>

#include "impl/allocator/allocator.hpp"
#include "impl/allocator/trace_allocation_tracker.hpp"
#include "llrt/rtoptions.hpp"

namespace tt::tt_metal {

namespace {

thread_local std::vector<size_t> pending_traceback_ids;
thread_local std::vector<std::unordered_set<const TraceAllocationTracker*>> corruptible_allocation_scope_stack;
thread_local std::vector<std::string> allocation_context_stack;
const std::string empty_context;

void erase_pending_traceback_id(size_t buffer_unique_id) { std::erase(pending_traceback_ids, buffer_unique_id); }

void erase_pending_traceback_ids(const std::unordered_map<size_t, std::string>& allocations) {
    std::erase_if(pending_traceback_ids, [&allocations](size_t buffer_unique_id) {
        return allocations.contains(buffer_unique_id);
    });
}

struct TracebackAllocatorRegistry {
    std::mutex mutex;
    std::unordered_set<AllocatorImpl*> allocators;
};

TracebackAllocatorRegistry& traceback_allocator_registry() {
    static ttsl::Indestructible<TracebackAllocatorRegistry> registry;
    return registry.get();
}

}  // namespace

bool trace_allocation_tracking_enabled() { return llrt::RunTimeOptions::get_trace_allocation_tracking_enabled(); }

bool trace_allocation_diagnostics_enabled() { return llrt::RunTimeOptions::get_trace_allocation_diagnostics_enabled(); }

bool trace_allocation_skip_program_cache_enabled() {
    return llrt::RunTimeOptions::get_trace_allocation_skip_program_cache_enabled();
}

void push_allocation_context(std::string_view ctx) { allocation_context_stack.emplace_back(ctx); }

void pop_allocation_context() {
    TT_ASSERT(!allocation_context_stack.empty(), "pop_allocation_context called with empty stack");
    allocation_context_stack.pop_back();
}

const std::string& current_allocation_context() {
    return allocation_context_stack.empty() ? empty_context : allocation_context_stack.back();
}

bool allocation_context_contains(std::string_view ctx) {
    return std::any_of(
        allocation_context_stack.begin(), allocation_context_stack.end(), [ctx](const std::string& entry) {
            return entry == ctx;
        });
}

void push_corruptible_allocation_scope(const std::vector<const TraceAllocationTracker*>& trackers) {
    corruptible_allocation_scope_stack.emplace_back(trackers.begin(), trackers.end());
}

void pop_corruptible_allocation_scope() {
    TT_ASSERT(!corruptible_allocation_scope_stack.empty(), "pop_corruptible_allocation_scope called with empty stack");
    corruptible_allocation_scope_stack.pop_back();
}

TraceAllocationTracker::TraceAllocationTracker() :
    tracking_enabled_(trace_allocation_tracking_enabled()),
    traceback_capture_enabled_(tracking_enabled_ && trace_allocation_diagnostics_enabled()),
    skip_program_cache_(trace_allocation_skip_program_cache_enabled()) {}

bool TraceAllocationTracker::in_corruptible_allocation_scope() const {
    return std::any_of(
        corruptible_allocation_scope_stack.rbegin(),
        corruptible_allocation_scope_stack.rend(),
        [this](const auto& trackers) { return trackers.contains(this); });
}

void TraceAllocationTracker::verify_safe_allocation() const {
    if (!allocations_unsafe_ || allocation_context_contains("trace_storage")) {
        return;
    }

    // Emit at most once per host thread for the process lifetime, shared across all allocator instances.
    thread_local static bool warning_generated = false;
    if (!warning_generated) {
        log_warning(
            tt::LogMetal,
            "Allocating device buffers is potentially unsafe due to the existence of an active trace. These buffers "
            "may be corrupted once a trace is executed if they are not released before then. Use the trace allocation "
            "tracker to verify.");
        warning_generated = true;
    }
}

void TraceAllocationTracker::clear() {
    if (traceback_capture_enabled_) {
        erase_pending_traceback_ids(unsafe_allocation_contexts_);
    }
    unsafe_allocation_contexts_.clear();
    unsafe_tracked_ids_by_manager_and_trace_.clear();
    active_traces_by_manager_.clear();
    allocations_unsafe_ = false;
}

void TraceAllocationTracker::register_active_trace(
    SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id) {
    if (!active_traces_by_manager_[manager_id].insert(trace_id).second) {
        return;
    }

    if (tracking_enabled_) {
        unsafe_tracked_ids_by_manager_and_trace_[manager_id].try_emplace(trace_id);
    } else {
        allocations_unsafe_ = true;
    }
}

void TraceAllocationTracker::unregister_active_trace(
    SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id) {
    auto active_manager_it = active_traces_by_manager_.find(manager_id);
    if (active_manager_it == active_traces_by_manager_.end() || active_manager_it->second.erase(trace_id) == 0) {
        return;
    }
    if (active_manager_it->second.empty()) {
        active_traces_by_manager_.erase(active_manager_it);
    }

    allocations_unsafe_ = !tracking_enabled_ && !active_traces_by_manager_.empty();
    if (!tracking_enabled_) {
        return;
    }

    auto unsafe_manager_it = unsafe_tracked_ids_by_manager_and_trace_.find(manager_id);
    TT_ASSERT(unsafe_manager_it != unsafe_tracked_ids_by_manager_and_trace_.end());
    auto trace_it = unsafe_manager_it->second.find(trace_id);
    TT_ASSERT(trace_it != unsafe_manager_it->second.end());
    auto removed_buffer_ids = std::move(trace_it->second);
    unsafe_manager_it->second.erase(trace_it);
    if (unsafe_manager_it->second.empty()) {
        unsafe_tracked_ids_by_manager_and_trace_.erase(unsafe_manager_it);
    }
    for (size_t buffer_unique_id : removed_buffer_ids) {
        this->retire_buffer_if_unreferenced(buffer_unique_id);
    }
}

void TraceAllocationTracker::unregister_active_traces(SubDeviceManagerId manager_id) {
    if (active_traces_by_manager_.erase(manager_id) == 0) {
        return;
    }

    allocations_unsafe_ = !tracking_enabled_ && !active_traces_by_manager_.empty();
    if (!tracking_enabled_) {
        return;
    }

    auto unsafe_manager_it = unsafe_tracked_ids_by_manager_and_trace_.find(manager_id);
    TT_ASSERT(unsafe_manager_it != unsafe_tracked_ids_by_manager_and_trace_.end());
    std::unordered_set<size_t> removed_buffer_ids;
    for (const auto& trace_buffers : unsafe_manager_it->second) {
        removed_buffer_ids.insert(trace_buffers.second.begin(), trace_buffers.second.end());
    }
    unsafe_tracked_ids_by_manager_and_trace_.erase(unsafe_manager_it);
    for (size_t buffer_unique_id : removed_buffer_ids) {
        this->retire_buffer_if_unreferenced(buffer_unique_id);
    }
}

void TraceAllocationTracker::retire_buffer_if_unreferenced(size_t buffer_unique_id) {
    for (const auto& manager_traces : unsafe_tracked_ids_by_manager_and_trace_) {
        for (const auto& trace_buffers : manager_traces.second) {
            if (trace_buffers.second.contains(buffer_unique_id)) {
                return;
            }
        }
    }

    const bool was_tracked = unsafe_allocation_contexts_.erase(buffer_unique_id) > 0;
    if (was_tracked && traceback_capture_enabled_) {
        erase_pending_traceback_id(buffer_unique_id);
    }
}

void TraceAllocationTracker::record_allocation_if_unsafe(const Buffer* buffer) {
    if (buffer->buffer_type() == BufferType::TRACE || unsafe_tracked_ids_by_manager_and_trace_.empty() ||
        allocation_context_contains("trace_storage")) {
        return;
    }

    const auto& allocation_context = current_allocation_context();
    if (this->in_corruptible_allocation_scope() ||
        (skip_program_cache_ && allocation_context.starts_with(kProgramCacheAllocationContextPrefix))) {
        return;
    }

    for (auto& manager_traces : unsafe_tracked_ids_by_manager_and_trace_) {
        for (auto& trace_buffers : manager_traces.second) {
            trace_buffers.second.insert(buffer->unique_id());
        }
    }
    unsafe_allocation_contexts_[buffer->unique_id()] = allocation_context;
    if (traceback_capture_enabled_) {
        pending_traceback_ids.push_back(buffer->unique_id());
    }
}

void TraceAllocationTracker::record_deallocation(size_t buffer_unique_id) {
    for (auto& manager_traces : unsafe_tracked_ids_by_manager_and_trace_) {
        for (auto& trace_buffers : manager_traces.second) {
            trace_buffers.second.erase(buffer_unique_id);
        }
    }
    const bool was_tracked = unsafe_allocation_contexts_.erase(buffer_unique_id) > 0;
    if (was_tracked && traceback_capture_enabled_) {
        erase_pending_traceback_id(buffer_unique_id);
    }
}

void TraceAllocationTracker::record_all_deallocations() {
    for (auto& manager_traces : unsafe_tracked_ids_by_manager_and_trace_) {
        for (auto& trace_buffers : manager_traces.second) {
            trace_buffers.second.clear();
        }
    }
    if (traceback_capture_enabled_) {
        erase_pending_traceback_ids(unsafe_allocation_contexts_);
    }
    unsafe_allocation_contexts_.clear();
}

std::unordered_map<size_t, std::string> TraceAllocationTracker::get_unsafe_tracked_ids(
    SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id) const {
    std::unordered_map<size_t, std::string> result;
    auto manager_it = unsafe_tracked_ids_by_manager_and_trace_.find(manager_id);
    if (manager_it == unsafe_tracked_ids_by_manager_and_trace_.end()) {
        return result;
    }
    auto trace_it = manager_it->second.find(trace_id);
    if (trace_it == manager_it->second.end()) {
        return result;
    }

    for (size_t buffer_unique_id : trace_it->second) {
        auto context_it = unsafe_allocation_contexts_.find(buffer_unique_id);
        result.emplace(
            buffer_unique_id, context_it == unsafe_allocation_contexts_.end() ? std::string{} : context_it->second);
    }
    return result;
}

void TraceAllocationTracker::remove_unsafe_tracked_id(size_t buffer_unique_id) {
    this->record_deallocation(buffer_unique_id);
}

void TraceAllocationTracker::collect_unsafe_tracked_ids(std::unordered_set<size_t>& ids) const {
    for (const auto& allocation : unsafe_allocation_contexts_) {
        ids.insert(allocation.first);
    }
}

std::vector<size_t> drain_pending_traceback_ids() {
    std::vector<size_t> result;
    result.swap(pending_traceback_ids);
    return result;
}

void register_traceback_allocator(AllocatorImpl* allocator) {
    auto& registry = traceback_allocator_registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.allocators.insert(allocator);
}

void unregister_traceback_allocator(AllocatorImpl* allocator) {
    auto& registry = traceback_allocator_registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.allocators.erase(allocator);
}

std::unordered_set<size_t> get_all_unsafe_tracked_ids() {
    std::unordered_set<size_t> result;
    auto& registry = traceback_allocator_registry();
    std::lock_guard<std::mutex> registry_lock(registry.mutex);
    for (const auto* allocator : registry.allocators) {
        std::lock_guard<std::mutex> allocator_lock(allocator->mutex_);
        allocator->trace_allocation_tracker_.collect_unsafe_tracked_ids(result);
    }
    return result;
}

}  // namespace tt::tt_metal
