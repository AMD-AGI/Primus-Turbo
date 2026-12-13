/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// primus_turbo.zero._C: the Zero* collective GEMMs (gfx1250, gfx950) and ZeroEP (gfx1250). An
// extension of its own, built for one architecture, so zero/build.sh rebuilds it without the rest
// of Primus-Turbo.

#include <torch/extension.h>

#include "zero_collective.hpp"
#include "zero_ep.hpp"

namespace zero_collective = primus_turbo::pytorch::zero_collective;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef PRIMUS_TURBO_GFX1250
    namespace zero_ep = primus_turbo::pytorch::zero_ep;
    // ********* ZeroEP (SDMA expert-parallel dispatch) *********
    auto ep_module = m.def_submodule("ep", "ZeroEP: MoE dispatch over user-mode SDMA queues");
    pybind11::class_<zero_ep::Engine>(ep_module, "Engine")
        .def(pybind11::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                            const std::vector<int64_t> &, const std::vector<int64_t> &, int64_t>())
        .def("add_routing_slots", &zero_ep::Engine::add_routing_slots)
        .def("add_payload_slots", &zero_ep::Engine::add_payload_slots)
        .def("reset_payload_slots", &zero_ep::Engine::reset_payload_slots)
        .def("num_routing_slots", &zero_ep::Engine::num_routing_slots)
        .def("num_payload_slots", &zero_ep::Engine::num_payload_slots)
        .def("dispatch", &zero_ep::Engine::dispatch)
        .def("replay", &zero_ep::Engine::replay)
        .def("wait", &zero_ep::Engine::wait)
        .def("permuted_probs", &zero_ep::Engine::permuted_probs)
        .def("combine_post", &zero_ep::Engine::combine_post)
        .def("combine_final", &zero_ep::Engine::combine_final)
        .def("release", &zero_ep::Engine::release)
        .def("overflow_flag", &zero_ep::Engine::overflow_flag)
        .def("destroy", &zero_ep::Engine::destroy)
        .def_static("routing_slot_bytes", &zero_ep::Engine::routing_slot_bytes)
        .def_static("payload_signal_bytes", &zero_ep::Engine::payload_signal_bytes)
        .def_static("combine_ctrl_bytes", &zero_ep::Engine::combine_ctrl_bytes);
#endif

    // ********* Zero* collective GEMMs (device-issued SDMA pushes) *********
    auto collective_module =
        m.def_submodule("collective", "Zero* collective GEMMs: SDMA pushes posted by the GPU");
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
             pybind11::arg("chain") = false)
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
    collective_module.def("gemm_tiles", &zero_collective::gemm_tiles);
    collective_module.def("gemm", &zero_collective::gemm, pybind11::arg("a"), pybind11::arg("b"),
                          pybind11::arg("c"), pybind11::arg("tile"));
    collective_module.def(
        "ag_gemm", &zero_collective::ag_gemm, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("out"), pybind11::arg("bank"), pybind11::arg("flags"), pybind11::arg("epoch"),
        pybind11::arg("num_ranks"), pybind11::arg("rank"), pybind11::arg("chunks"),
        pybind11::arg("seg_swizzle"), pybind11::arg("tile"));
    collective_module.def("gemm_rs", &zero_collective::gemm_rs, pybind11::arg("a"),
                          pybind11::arg("b"), pybind11::arg("out"), pybind11::arg("stage"),
                          pybind11::arg("bank"), pybind11::arg("flags"), pybind11::arg("counters"),
                          pybind11::arg("epoch"), pybind11::arg("num_ranks"), pybind11::arg("rank"),
                          pybind11::arg("chunks"), pybind11::arg("tile"),
                          pybind11::arg("first_tile") = 0, pybind11::arg("num_tiles") = 0);
    collective_module.def("gemm_rs_multi", &zero_collective::gemm_rs_multi, pybind11::arg("a"),
                          pybind11::arg("b"), pybind11::arg("out"), pybind11::arg("stage"),
                          pybind11::arg("bank"), pybind11::arg("flags"), pybind11::arg("counters"),
                          pybind11::arg("epoch"), pybind11::arg("num_ranks"), pybind11::arg("rank"),
                          pybind11::arg("chunks"), pybind11::arg("tile"),
                          pybind11::arg("first_tile"), pybind11::arg("num_tiles"));
    collective_module.def("a2a_gemm", &zero_collective::a2a_gemm, pybind11::arg("a"),
                          pybind11::arg("b"), pybind11::arg("out"), pybind11::arg("bank"),
                          pybind11::arg("flags"), pybind11::arg("epoch"),
                          pybind11::arg("num_ranks"), pybind11::arg("rank"),
                          pybind11::arg("chunks"), pybind11::arg("stagger"), pybind11::arg("tile"));
    collective_module.def("gemm_a2a", &zero_collective::gemm_a2a, pybind11::arg("a"),
                          pybind11::arg("b"), pybind11::arg("out"), pybind11::arg("stage"),
                          pybind11::arg("counters"), pybind11::arg("num_ranks"),
                          pybind11::arg("rank"), pybind11::arg("chunks"), pybind11::arg("tile"),
                          pybind11::arg("split_ws")       = std::nullopt,
                          pybind11::arg("split_counters") = std::nullopt);
    collective_module.def("gemm_wgrad", &zero_collective::gemm_wgrad, pybind11::arg("a"),
                          pybind11::arg("b"), pybind11::arg("dw"), pybind11::arg("split"),
                          pybind11::arg("workspace"), pybind11::arg("counters"),
                          pybind11::arg("segments")  = std::vector<int64_t>{},
                          pybind11::arg("arrival")   = std::vector<int64_t>{},
                          pybind11::arg("seg_range") = std::vector<int64_t>{});
    collective_module.def(
        "a2a_gemm_wgrad", &zero_collective::a2a_gemm_wgrad, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("out"), pybind11::arg("bank"), pybind11::arg("flags"), pybind11::arg("epoch"),
        pybind11::arg("num_ranks"), pybind11::arg("rank"), pybind11::arg("chunks"),
        pybind11::arg("stagger"), pybind11::arg("tile"), pybind11::arg("wa"), pybind11::arg("wb"),
        pybind11::arg("dw"), pybind11::arg("segments"), pybind11::arg("arrival"),
        pybind11::arg("seg_range"), pybind11::arg("w_first"));
}
