/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// primus_zero._C: ZeroEP, the Zero* SDMA collectives, the Zero GEMM tile and the Zero* collective
// GEMMs, one submodule each. Built for one of gfx1250 and gfx950.

#include <torch/extension.h>

#include "zero_collective.hpp"
#include "zero_collective_gemm.hpp"
#include "zero_ep.hpp"
#include "zero_gemm.hpp"

namespace zero_collective = primus_turbo::pytorch::zero_collective;
namespace zero_ep         = primus_turbo::pytorch::zero_ep;
namespace zero_gemm       = primus_turbo::pytorch::zero_gemm;
namespace zero_cgemm      = primus_turbo::pytorch::zero_collective_gemm;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // ********* ZeroEP (SDMA expert-parallel dispatch) *********
    auto ep_module = m.def_submodule("ep", "ZeroEP: MoE dispatch over user-mode SDMA queues");
    pybind11::class_<zero_ep::Engine>(ep_module, "Engine")
        .def(pybind11::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                            const std::vector<int64_t> &, const std::vector<int64_t> &, int64_t,
                            const std::vector<int64_t> &, const std::string &>())
        .def("add_routing_buffers", &zero_ep::Engine::add_routing_buffers)
        .def("add_staging_buffers", &zero_ep::Engine::add_staging_buffers)
        .def("reset_staging_buffers", &zero_ep::Engine::reset_staging_buffers)
        .def("num_routing_buffers", &zero_ep::Engine::num_routing_buffers)
        .def("num_staging_buffers", &zero_ep::Engine::num_staging_buffers)
        .def("dispatch", &zero_ep::Engine::dispatch)
        .def("replay", &zero_ep::Engine::replay)
        .def("wait", &zero_ep::Engine::wait)
        .def("counts", &zero_ep::Engine::counts)
        .def("permuted_probs", &zero_ep::Engine::permuted_probs)
        .def("combine_post", &zero_ep::Engine::combine_post)
        .def("combine_final", &zero_ep::Engine::combine_final)
        .def("release", &zero_ep::Engine::release)
        .def("overflow_flag", &zero_ep::Engine::overflow_flag)
        .def("destroy", &zero_ep::Engine::destroy)
        .def_static("routing_buffer_bytes", &zero_ep::Engine::routing_buffer_bytes)
        .def_static("staging_signal_bytes", &zero_ep::Engine::staging_signal_bytes)
        .def_static("combine_ctrl_bytes", &zero_ep::Engine::combine_ctrl_bytes)
        .def_static("kfd_node", &zero_ep::Engine::kfd_node)
        .def_static("arch", &zero_ep::Engine::arch)
        .def_static("rows_uncached", &zero_ep::Engine::rows_uncached);

    // ********* Zero* SDMA collectives (device-issued SDMA pushes) *********
    auto collective_module =
        m.def_submodule("collective", "Zero* collectives: SDMA pushes posted by the GPU");
    pybind11::class_<zero_collective::Poster>(collective_module, "Poster")
        .def(pybind11::init<const std::string &, int64_t, int64_t>(), pybind11::arg("owner"),
             pybind11::arg("num_queues"), pybind11::arg("first_engine") = 0)
        .def(pybind11::init<const std::string &, const std::vector<int64_t> &>(),
             pybind11::arg("owner"), pybind11::arg("engines"))
        .def("post", &zero_collective::Poster::post)
        .def("post_pieces", &zero_collective::Poster::post_pieces, pybind11::arg("chunks"),
             pybind11::arg("chunk_bytes"), pybind11::arg("srcs"), pybind11::arg("dsts"),
             pybind11::arg("flags"), pybind11::arg("polls"), pybind11::arg("poll_ref"),
             pybind11::arg("poll_ge"), pybind11::arg("flag_value"), pybind11::arg("blocks") = 0,
             pybind11::arg("order_rot") = std::vector<int64_t>{}, pybind11::arg("defer") = false,
             pybind11::arg("pair")  = static_cast<zero_collective::Poster *>(nullptr),
             pybind11::arg("chain") = false, pybind11::arg("signal") = true,
             pybind11::arg("epoch_word") = 0, pybind11::arg("bank_bytes") = 0,
             pybind11::arg("epoch_floor") = 0)
        .def("post_xfers", &zero_collective::Poster::post_xfers, pybind11::arg("chunks"),
             pybind11::arg("xfers"), pybind11::arg("poll_ref"), pybind11::arg("poll_ge"),
             pybind11::arg("flag_value"), pybind11::arg("defer") = false,
             pybind11::arg("pair")       = static_cast<zero_collective::Poster *>(nullptr),
             pybind11::arg("epoch_word") = 0, pybind11::arg("bank_bytes") = 0,
             pybind11::arg("epoch_floor") = 0)
        .def("join", &zero_collective::Poster::join)
        .def("queue_state", &zero_collective::Poster::queue_state)
        .def("num_queues", &zero_collective::Poster::num_queues)
        .def("destroy", &zero_collective::Poster::destroy);
    collective_module.def("arch", &zero_collective::arch);
    collective_module.def("max_copy_bytes", &zero_collective::max_copy_bytes);
    collective_module.def("kfd_node", &zero_collective::kfd_node, pybind11::arg("device"));
    collective_module.def("link_engine", &zero_collective::link_engine, pybind11::arg("node"),
                          pybind11::arg("peer"));
    collective_module.def("num_engines", &zero_collective::num_engines, pybind11::arg("node"));
    collective_module.def("lane_queues", &zero_collective::lane_queues, pybind11::arg("owner"));
    collective_module.def(
        "reduce", &zero_collective::reduce, pybind11::arg("own"), pybind11::arg("bank"),
        pybind11::arg("out"), pybind11::arg("flags"), pybind11::arg("epoch"),
        pybind11::arg("slot_bytes"), pybind11::arg("num_ranks"), pybind11::arg("rank"),
        pybind11::arg("chunks"), pybind11::arg("num_blocks"), pybind11::arg("epoch_word") = 0,
        pybind11::arg("bank_bytes") = 0, pybind11::arg("epoch_floor") = 0,
        pybind11::arg("done") = 0, pybind11::arg("tiles") = 0);
    collective_module.def("join_call", &zero_collective::join_call, pybind11::arg("posters"),
                          pybind11::arg("epoch_word"), pybind11::arg("epoch_floor"),
                          pybind11::arg("counters"), pybind11::arg("counts"));

    // ********* Zero GEMM tile *********
    auto gemm_module = m.def_submodule("gemm", "Zero GEMM tile: plain and weight-gradient GEMMs");
    gemm_module.def("gemm_tiles", &zero_gemm::gemm_tiles);
    gemm_module.def("gemm", &zero_gemm::gemm, pybind11::arg("a"), pybind11::arg("b"),
                    pybind11::arg("c"), pybind11::arg("tile"));
    gemm_module.def("gemm_wgrad", &zero_gemm::gemm_wgrad, pybind11::arg("a"), pybind11::arg("b"),
                    pybind11::arg("dw"), pybind11::arg("split"), pybind11::arg("workspace"),
                    pybind11::arg("counters"), pybind11::arg("segments") = std::vector<int64_t>{});

    // ********* Zero* collective GEMMs (GEMM tiles fused with the SDMA pushes) *********
    auto collective_gemm_module =
        m.def_submodule("collective_gemm", "Zero* collective GEMMs: AG/RS/A2A fused with GEMM");
    collective_gemm_module.def(
        "ag_gemm", &zero_cgemm::ag_gemm, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("out"), pybind11::arg("bank"), pybind11::arg("flags"), pybind11::arg("epoch"),
        pybind11::arg("num_ranks"), pybind11::arg("rank"), pybind11::arg("chunks"),
        pybind11::arg("seg_swizzle"), pybind11::arg("tile"), pybind11::arg("epoch_word") = 0,
        pybind11::arg("bank_bytes") = 0, pybind11::arg("epoch_floor") = 0);
    collective_gemm_module.def(
        "gemm_rs", &zero_cgemm::gemm_rs, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("out"), pybind11::arg("stage"), pybind11::arg("bank"), pybind11::arg("flags"),
        pybind11::arg("counters"), pybind11::arg("epoch"), pybind11::arg("num_ranks"),
        pybind11::arg("rank"), pybind11::arg("chunks"), pybind11::arg("tile"),
        pybind11::arg("first_tile") = 0, pybind11::arg("num_tiles") = 0,
        pybind11::arg("epoch_word") = 0, pybind11::arg("bank_bytes") = 0,
        pybind11::arg("epoch_floor") = 0);
    collective_gemm_module.def(
        "a2a_gemm", &zero_cgemm::a2a_gemm, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("out"), pybind11::arg("bank"), pybind11::arg("flags"), pybind11::arg("epoch"),
        pybind11::arg("num_ranks"), pybind11::arg("rank"), pybind11::arg("chunks"),
        pybind11::arg("stagger"), pybind11::arg("tile"), pybind11::arg("epoch_word") = 0,
        pybind11::arg("bank_bytes") = 0, pybind11::arg("epoch_floor") = 0);
    collective_gemm_module.def("gemm_a2a", &zero_cgemm::gemm_a2a, pybind11::arg("a"),
                               pybind11::arg("b"), pybind11::arg("out"), pybind11::arg("stage"),
                               pybind11::arg("counters"), pybind11::arg("num_ranks"),
                               pybind11::arg("rank"), pybind11::arg("chunks"),
                               pybind11::arg("tile"), pybind11::arg("epoch_word") = 0,
                               pybind11::arg("bank_bytes") = 0, pybind11::arg("epoch_floor") = 0);
}
