#include "cpu_backend_impl.h"

namespace mtiny {

void CpuComputeGraph::add_dispatch(Pipeline* pipeline, DescriptorSet* descriptors,
                                   const uint32_t workgroups[3]) {
    Command cmd;
    cmd.type = CmdType::Dispatch;
    cmd.dispatch.pipeline = pipeline;
    cmd.dispatch.descriptors = descriptors;
    cmd.dispatch.workgroups[0] = workgroups[0];
    cmd.dispatch.workgroups[1] = workgroups[1];
    cmd.dispatch.workgroups[2] = workgroups[2];
    commands_.push_back(std::move(cmd));
}

void CpuComputeGraph::add_barrier(PipelineStageFlags src, PipelineStageFlags dst) {
    Command cmd;
    cmd.type = CmdType::Barrier;
    cmd.barrier.src = src;
    cmd.barrier.dst = dst;
    commands_.push_back(cmd);
}

void CpuComputeGraph::add_copy(Buffer* dst, Buffer* src, size_t size) {
    Command cmd;
    cmd.type = CmdType::Copy;
    cmd.copy.dst = dst;
    cmd.copy.src = src;
    cmd.copy.size = size;
    commands_.push_back(cmd);
}

Error CpuComputeGraph::execute() {
    // For now, just execute each command sequentially using backend dispatch
    // In a real implementation, this would record all commands into a single command buffer
    for (const auto& cmd : commands_) {
        if (cmd.type == CmdType::Dispatch) {
            // Get backend from pipeline
            Backend* backend = cmd.dispatch.pipeline->backend();
            if (!backend) return Error::INVALID_ARGUMENT;

            Error err = backend->dispatch(cmd.dispatch.pipeline,
                                          cmd.dispatch.descriptors,
                                          cmd.dispatch.workgroups);
            if (err != Error::SUCCESS) return err;
        } else if (cmd.type == CmdType::Barrier) {
            // Barrier - for now just wait idle
            // In real implementation, use pipeline barriers
            for (const auto& c : commands_) {
                if (c.type == CmdType::Dispatch) {
                    Backend* backend = c.dispatch.pipeline->backend();
                    if (backend) backend->wait_idle();
                    break;
                }
            }
        } else if (cmd.type == CmdType::Copy) {
            Backend* backend = cmd.copy.dst->backend();
            if (!backend) return Error::INVALID_ARGUMENT;
            backend->copy_buffer(cmd.copy.dst, cmd.copy.src, cmd.copy.size);
        }
    }

    commands_.clear();
    return Error::SUCCESS;
}

} // namespace mtiny